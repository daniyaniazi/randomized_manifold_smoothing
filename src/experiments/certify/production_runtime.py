"""Opt-in timing for the normal single-sigma CelebA certification loop."""
import csv
import time
import torch
from src.experiments.certify.runtime_neighbors import timed_neighbors


class ProductionRuntime:
    def __init__(self, path, device):
        self.path = path
        self.device = device
        self.reset()

    def reset(self):
        self.ann = self.fetch = self.pca = 0.0
        self.pca_calls = 0

    def sync(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def attach(self, smoother):
        # Instrument this production smoother, preserving its PCA implementation.
        if not hasattr(smoother, '_fit_pca'):
            return
        original_fit = smoother._fit_pca

        def neighbors(anchor):
            rows, query, fetch = timed_neighbors(smoother.index, anchor, smoother.knn_k)
            self.ann += query
            self.fetch += fetch
            return rows

        def fit(rows):
            start = time.perf_counter()
            result = original_fit(rows)
            self.pca += time.perf_counter() - start
            self.pca_calls += 1
            return result

        smoother._get_neighbors = neighbors
        smoother._fit_pca = fit

    def write(self, row):
        exists = self.path.exists()
        with self.path.open('a', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if not exists:
                writer.writeheader()
            writer.writerow(row)


from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def production_pca_backend(backend):
    """Temporarily select manifold PCA for this isolated profiling invocation.

    Also applies to later volume and visualization manifold smoothers. Restore
    the ordinary implementation even if the production run raises an error.
    """
    if backend == 'sklearn':
        yield
        return
    if backend not in ('numpy_cpu', 'torch_cpu'):
        raise ValueError(f'Unsupported production PCA backend: {backend}')
    from src.experiments.certify.runtime_pca_backends import fit_runtime_pca

    def fit(neighbors, eps_eig=1e-6, n_components=None):
        components = min(neighbors.shape) if n_components is None else int(n_components)
        return fit_runtime_pca(neighbors, components, eps_eig, backend)[0]

    with patch('src.smoothing.manifold.fit_local_pca', fit):
        yield
