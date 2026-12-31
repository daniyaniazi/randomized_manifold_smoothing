import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from src.experiments.certify.production_runtime import ProductionRuntime
from src.experiments.certify.test_runtime_neighbors import FakeAnnoy
from src.indexing.types import NeighborIndex
from src.smoothing.manifold import ManifoldSmoother


class ProductionTimingTest(unittest.TestCase):
    def test_backend_selection_and_restoration(self):
        from src.experiments.certify.production_runtime import production_pca_backend
        import src.smoothing.manifold as manifold
        from sklearn.decomposition import PCA
        original = manifold.fit_local_pca
        rows = np.random.default_rng(73).normal(size=(6, 9)).astype(np.float32)
        for backend in ('numpy_cpu', 'torch_cpu'):
            for components in (2, None):
                with self.subTest(backend=backend, components=components):
                    with production_pca_backend(backend):
                        actual = manifold.fit_local_pca(rows, n_components=components)
                        expected = PCA(n_components=components, svd_solver='full').fit(rows)
                        np.testing.assert_allclose(actual.evals,
                            np.maximum(expected.explained_variance_, 1e-6), rtol=2e-5, atol=1e-6)
                    self.assertIs(manifold.fit_local_pca, original)
        with self.assertRaisesRegex(RuntimeError, 'test failure'):
            with production_pca_backend('numpy_cpu'):
                raise RuntimeError('test failure')
        self.assertIs(manifold.fit_local_pca, original)

    def test_repeated_geometry_preserves_pca(self):
        rows = np.random.default_rng(73).normal(size=(6, 4)).astype(np.float32)
        index = NeighborIndex('annoy', 4, 'euclidean', index=FakeAnnoy(rows))
        sm = ManifoldSmoother(sigma=.1, index=index, knn_k=4, pca_dim=2)
        anchor = np.ones(4, dtype=np.float32)
        reference = sm.compute_pca(anchor)
        with tempfile.TemporaryDirectory() as tmp:
            profile = ProductionRuntime(Path(tmp) / 'runtime.csv', torch.device('cpu'))
            profile.attach(sm)
            for _ in range(2):
                actual = sm.compute_pca(anchor)
                np.testing.assert_allclose(actual.pca.evals, reference.pca.evals)
                np.testing.assert_allclose(actual.pca.evecs, reference.pca.evecs)
            self.assertEqual(profile.pca_calls, 2)
            self.assertGreater(profile.pca, 0)
            profile.reset()
            self.assertEqual(profile.pca_calls, 0)
            profile.write({'idx': 0, 'wall_clock_seconds': 1.0})
            profile.write({'idx': 1, 'wall_clock_seconds': 2.0})
            self.assertEqual(len(profile.path.read_text().splitlines()), 3)


if __name__ == '__main__':
    unittest.main()
