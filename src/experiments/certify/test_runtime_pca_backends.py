"""Small numerical checks against full sklearn PCA, invariant to vector signs."""
import unittest
import numpy as np
import torch
from sklearn.decomposition import PCA
from src.experiments.certify.runtime_pca_backends import fit_runtime_pca


class RuntimePCATest(unittest.TestCase):
    def check_backend(self, backend):
        x = np.random.default_rng(73).normal(size=(20, 35)).astype(np.float32)
        reference = PCA(n_components=8, svd_solver="full").fit(x)
        actual, seconds, incoming, outgoing = fit_runtime_pca(x, 8, 1e-6, backend)
        np.testing.assert_allclose(actual.mean, reference.mean_, atol=1e-6)
        np.testing.assert_allclose(actual.evals, reference.explained_variance_, rtol=2e-5)
        np.testing.assert_allclose(actual.evecs @ actual.evecs.T,
            reference.components_.T @ reference.components_, atol=2e-5)
        self.assertGreater(seconds, 0)
        self.assertGreaterEqual(incoming, 0)
        self.assertGreaterEqual(outgoing, 0)

    def test_nonfinite_rejected(self):
        with self.assertRaisesRegex(ValueError, "NaN or infinity"):
            fit_runtime_pca(np.full((4, 6), np.nan, dtype=np.float32), 2, 1e-6, "torch_gpu")

    def test_numpy(self):
        self.check_backend("numpy_cpu")

    def test_torch_cpu(self):
        self.check_backend("torch_cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA allocation required")
    def test_torch_gpu(self):
        self.check_backend("torch_gpu")


if __name__ == "__main__":
    unittest.main()
