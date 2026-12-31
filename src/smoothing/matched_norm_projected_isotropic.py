"""Isotropic PCA-subspace noise matched to manifold expected squared norm."""
import numpy as np
import torch
from .base import gaussian_noise
from .manifold import ManifoldSmoother


class MatchedNormProjectedIsotropicSmoother(ManifoldSmoother):
    """Use sigma*sqrt(trace(Lambda)/m) in each retained PCA direction.

    Lambda contains the retained, floored manifold eigenvalues. The basis,
    trace, and adjusted standard deviation stay fixed at the original anchor.
    This matches manifold smoothing with scale_noise=False.
    """
    def __init__(self, sigma, index, knn_k=32, eps_eig=1e-6,
                 pca_dim=None, scale_noise=False):
        if scale_noise:
            raise ValueError('Matched norm baselines require scale_noise=False')
        super().__init__(sigma, index, knn_k, eps_eig, False, pca_dim)

    def active_dim(self, pca):
        return pca.n_components

    def noise_std(self, pca):
        return float(self.sigma * np.sqrt(np.sum(pca.evals, dtype=np.float64) / self.active_dim(pca)))

    def certificate_eigenvalues(self, pca):
        # Radius is already in Euclidean units, not whitened coordinates.
        return np.ones(self.active_dim(pca), dtype=np.float32)

    def _sample_from_pca(self, anchor, pca):
        return anchor + gaussian_noise(pca.n_components, self.noise_std(pca)) @ pca.evecs.T

    def sample_batch_gpu(self, images, gpu_cache, indices):
        evecs = gpu_cache['evecs'][indices]
        evals = gpu_cache['evals'][indices]
        std = self.sigma * torch.sqrt(evals.sum(-1) / evals.shape[-1])
        noise = torch.randn_like(evals) * std[:, None]
        delta = torch.bmm(evecs, noise.unsqueeze(-1)).squeeze(-1)
        return images + delta.reshape(images.shape)
