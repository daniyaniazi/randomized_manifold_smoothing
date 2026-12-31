"""Ambient Gaussian noise matched to manifold expected squared norm."""
import torch
from .base import gaussian_noise
from .matched_norm_projected_isotropic import MatchedNormProjectedIsotropicSmoother


class MatchedNormAmbientIsotropicSmoother(MatchedNormProjectedIsotropicSmoother):
    """Use sigma*sqrt(trace(Lambda)/d) in all ambient directions."""
    def active_dim(self, pca):
        return pca.dim

    def _sample_from_pca(self, anchor, pca):
        return anchor + gaussian_noise(pca.dim, self.noise_std(pca))

    def sample_batch_gpu(self, images, gpu_cache, indices):
        evals = gpu_cache['evals'][indices]
        dim = images[0].numel()
        std = self.sigma * torch.sqrt(evals.sum(-1) / dim)
        return images + torch.randn_like(images) * std.reshape((-1,) + (1,) * (images.ndim - 1))
