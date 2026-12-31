import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src.smoothing.manifold import ManifoldSmoother


class PCACacheTests(unittest.TestCase):
    def test_incomplete_cache_fails_and_complete_cache_preserves_order(self):
        smoother = ManifoldSmoother(sigma=0.2, index=object())
        samples = SimpleNamespace(samples=[('b.jpg', 0), ('a.jpg', 1)])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cache.npz'
            entry = {'a_mean': np.array([1., 2.]),
                     'a_evals': np.array([2.]),
                     'a_evecs': np.array([[1.], [0.]])}
            np.savez(path, **entry)
            with self.assertRaisesRegex(ValueError, r'missing 1/2.*b.jpg'):
                smoother.build_gpu_cache_from_npz(samples, str(path), 'cpu')
            entry.update({'b_mean': np.array([3., 4.]),
                          'b_evals': np.array([3.]),
                          'b_evecs': np.array([[0.], [1.]])})
            np.savez(path, **entry)
            cache = smoother.build_gpu_cache_from_npz(samples, str(path), 'cpu')
            torch.testing.assert_close(cache['mean'], torch.tensor([[3., 4.], [1., 2.]]))
            torch.testing.assert_close(cache['evals'], torch.tensor([[3.], [2.]]))


if __name__ == '__main__':
    unittest.main()
