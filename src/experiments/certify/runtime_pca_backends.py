"""Explicit full-SVD PCA backends for the runtime experiment only."""
from time import perf_counter

import numpy as np

from src.smoothing.pca import LocalPCA


def fit_runtime_pca(neighbors, n_components, eps_eig, backend):
    """Return PCA, compute seconds, input-transfer seconds, output-transfer seconds.

    All backends center float32 data and use economy full SVD, then retain m
    components. GPU transfers are outside the synchronized compute timer.
    """
    k, dim = neighbors.shape
    if not 1 <= n_components <= min(k, dim):
        raise ValueError("Invalid retained PCA dimension")
    if not np.isfinite(neighbors).all():
        raise ValueError("PCA neighbors contain NaN or infinity")
    if backend == "numpy_cpu":
        start = perf_counter()
        mean = neighbors.mean(axis=0)
        centered = neighbors - mean
        u, singular, vt = np.linalg.svd(centered, full_matrices=False)
        ev = np.maximum(singular[:n_components] ** 2 / (k - 1), eps_eig)
        vectors = vt[:n_components].T.copy()
        elapsed = perf_counter() - start
        return LocalPCA(mean, ev, vectors), elapsed, 0.0, 0.0
    if backend not in ("torch_cpu", "torch_gpu"):
        raise ValueError(f"Unknown backend: {backend}")
    import torch
    device = "cuda" if backend == "torch_gpu" else "cpu"

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    sync()
    transfer_start = perf_counter()
    x = torch.from_numpy(neighbors).to(device)
    sync()
    input_seconds = perf_counter() - transfer_start if device == "cuda" else 0.0
    start = perf_counter()
    mean = x.mean(dim=0)
    centered = x - mean
    if device == "cuda":
        # Exact QR reduction avoids passing a huge rectangular matrix to gesvd.
        # X.T = Q R; R = U S Vh => PCA directions of X are Q U.
        q, r = torch.linalg.qr(centered.T, mode="reduced")
        del centered
        u, singular, vh = torch.linalg.svd(r, full_matrices=False, driver="gesvd")
        vectors = (q @ u[:, :n_components]).contiguous()
    else:
        u, singular, vh = torch.linalg.svd(centered, full_matrices=False)
        vectors = vh[:n_components].T.contiguous()
    ev = (singular[:n_components].square() / (k - 1)).clamp_min(eps_eig)
    sync()
    elapsed = perf_counter() - start
    output_start = perf_counter()
    result = LocalPCA(mean.cpu().numpy(), ev.cpu().numpy(), vectors.cpu().numpy())
    sync()
    output_seconds = perf_counter() - output_start if device == "cuda" else 0.0
    return result, elapsed, input_seconds, output_seconds
