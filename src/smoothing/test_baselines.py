import unittest
import numpy as np
import torch

from src.smoothing import (ProjectedIsotropicSmoother,
                           MatchedNormProjectedIsotropicSmoother,
                           MatchedNormAmbientIsotropicSmoother)
from src.smoothing.manifold import CachedPCA
from src.smoothing.pca import LocalPCA


class BaselineTests(unittest.TestCase):
    def test_projected_and_matched_noise_statistics(self):
        pca = LocalPCA(np.zeros(3), np.array([4., 1.], dtype=np.float32),
                       np.eye(3, dtype=np.float32)[:, :2])
        anchor = np.array([1., 2., 7.], dtype=np.float32)
        np.random.seed(19)
        for cls, expected, dim in [
            (ProjectedIsotropicSmoother, .04, 2),
            (MatchedNormProjectedIsotropicSmoother, .1, 2),
            (MatchedNormAmbientIsotropicSmoother, 1./15., 3),
        ]:
            smoother = cls(.2, None)
            samples = np.stack([smoother.sample_from_cached(CachedPCA(anchor, pca, None))
                                for _ in range(12000)]) - anchor
            np.testing.assert_allclose(np.var(samples, axis=0)[:dim], expected, rtol=.06)
            if dim == 2:
                np.testing.assert_array_equal(samples[:, 2], 0.)
            cache = {'evals': torch.tensor(pca.evals)[None],
                     'evecs': torch.tensor(pca.evecs)[None]}
            torch.manual_seed(19)
            images = torch.tensor(anchor).expand(12000, -1)
            output = smoother.sample_batch_gpu(images, cache, torch.zeros(12000, dtype=torch.long))
            np.testing.assert_allclose((output - images).var(0).numpy()[:dim], expected, rtol=.06)


if __name__ == '__main__':
    unittest.main()
