"""Equal-variance Gaussian smoothing within a fixed local PCA subspace."""
from __future__ import annotations

import numpy as np

from .manifold import ManifoldSmoother
from .pca import LocalPCA


class ProjectedIsotropicSmoother(ManifoldSmoother):
    """Add U epsilon to the original anchor, epsilon ~ N(0, sigma² I_m).

    Uses the same neighbors and retained basis as ManifoldSmoother. The
    effective PCA eigenvalues are ones, so inherited CPU/GPU sampling and
    certificate geometry use equal variance in every retained direction.
    raw_evals and explained_variance_ratio retain the fitted data spectrum
    for neighborhood diagnostics. No noise is added outside span(U).

    sigma is the subspace standard deviation; it does not automatically
    match the expected perturbation energy of covariance-shaped smoothing.
    """

    def __init__(self, sigma, index, knn_k=32, eps_eig=1e-6,
                 pca_dim=None, scale_noise=False):
        if scale_noise:
            raise ValueError("Projected isotropic smoothing requires scale_noise=False")
        super().__init__(sigma=sigma, index=index, knn_k=knn_k,
                         eps_eig=eps_eig, pca_dim=pca_dim, scale_noise=False)

    @staticmethod
    def _unit_spectrum(pca: LocalPCA) -> LocalPCA:
        return LocalPCA(mean=pca.mean, evecs=pca.evecs,
                        evals=np.ones_like(pca.evals), raw_evals=pca.raw_evals,
                        explained_variance_ratio=pca.explained_variance_ratio)

    def _fit_pca(self, neighbors):
        return self._unit_spectrum(super()._fit_pca(neighbors))

    def _sample_from_pca(self, anchor, pca):
        # Also accept caches produced by the manifold smoother.
        return super()._sample_from_pca(anchor, self._unit_spectrum(pca))

    def sample_batch_gpu(self, images, gpu_cache, indices):
        import torch
        evecs = gpu_cache['evecs'][indices]
        noise = torch.randn((images.shape[0], evecs.shape[-1]),
                            dtype=evecs.dtype, device=evecs.device) * self._sigma
        delta = torch.bmm(evecs, noise.unsqueeze(-1)).squeeze(-1)
        return images + delta.reshape(images.shape)

    def build_gpu_cache_from_npz(self, dataset, npz_path, device):
        import torch
        cache = super().build_gpu_cache_from_npz(dataset, npz_path, device)
        cache['evals'] = torch.ones_like(cache['evals'])
        return cache
