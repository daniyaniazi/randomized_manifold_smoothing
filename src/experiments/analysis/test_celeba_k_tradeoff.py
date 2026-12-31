"""Numerical checks for geometry diagnostics; no dataset/GPU required."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.experiments.analysis.celeba_k_tradeoff import (
    geometry_diagnostics, report, subspace_instability,
)


class GeometryTests(unittest.TestCase):
    def test_smallest_neighborhood_supports_100_dimensions(self):
        rng = np.random.default_rng(73)
        neighbors = rng.normal(size=(128, 110)).astype(np.float32)
        result = geometry_diagnostics(np.zeros(110, dtype=np.float32), neighbors, 100, 2, 73)
        self.assertEqual(result["resample_size"], 115)
        self.assertEqual(len(result["eigenvalues"]), 100)
        self.assertTrue(np.isfinite(result["subspace_instability"]))

    def test_subspace_distance_invariant_to_basis(self):
        basis = np.eye(6)[:, :2]
        rotation = np.array([[0., -1.], [1., 0.]])
        self.assertAlmostEqual(subspace_instability(basis, basis @ rotation), 0.)
        self.assertAlmostEqual(subspace_instability(basis, np.eye(6)[:, 2:4]), 1.)

    def test_flat_manifold_and_resample_decomposition(self):
        rng = np.random.default_rng(19)
        neighbors = np.column_stack([rng.normal(size=(80, 2)), np.zeros((80, 2))]).astype(np.float32)
        anchor = np.array([.1, -.2, 0., 0.], dtype=np.float32)
        result = geometry_diagnostics(anchor, neighbors, 2, 4, 73)
        self.assertLess(result["anchor_mse"], 1e-10)
        self.assertLess(result["subspace_instability"], 1e-5)
        off_plane = anchor.copy()
        off_plane[-1] = 2.
        result = geometry_diagnostics(off_plane, neighbors, 2, 4, 73)
        self.assertAlmostEqual(result["anchor_mse"], 1., places=6)
        self.assertAlmostEqual(np.mean(result["resample_anchor_mse"]),
                               result["resample_mean_reconstruction_mse"] +
                               result["resample_reconstruction_variance"], places=10)
        self.assertEqual(result, geometry_diagnostics(off_plane, neighbors, 2, 4, 73))

    def test_report_pairs_image_identity(self):
        import csv
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for k in [128, 256]:
                geometry = root / "geometry" / f"knn_{k}_pca_2"
                geometry.mkdir(parents=True)
                (geometry / "manifest.json").write_text(json.dumps({
                    "config": {"smoothing": {"knn_k": k},
                               "output": {"ablation_variant": f"knn_{k}_pca_2"}}
                }))
                for idx, image in enumerate(["a.jpg", "b.jpg"]):
                    (geometry / f"sample_{idx}.json").write_text(json.dumps({
                        "image_path": image, "knn_k": k, "subspace_instability": .1,
                        "anchor_mse": .2,
                    }))
                cert = root / "certification/smile_classification/celeba/certify/pixel_manifold/ablation/sigma_0_10/local_size_fixed_dim" / f"knn_{k}_pca_2"
                cert.mkdir(parents=True)
                # Reversed rows and an extra image must not affect paired rates.
                (cert / "results.csv").write_text(
                    "image_path,certified_correct,radius\nb.jpg,False,3\na.jpg,True,2\nextra.jpg,True,99\n")
            report(root, 2)
            with (root / "summary_d2.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(float(r["certified_accuracy"]) == .5 for r in rows))
            self.assertTrue(all(float(r["mean_correct_radius_zero_filled"]) == 1. for r in rows))
            self.assertTrue((root / "tradeoff_d2.pdf").exists())

    def test_local_fit_proxy_on_known_curved_manifold(self):
        # On y=x², the affine PCA line shifts away from the origin as the
        # symmetric neighborhood widens. This checks the proxy on known geometry.
        errors = []
        for width in [.1, .7]:
            x = np.linspace(-width, width, 80, dtype=np.float32)
            neighbors = np.column_stack([x, x ** 2])
            result = geometry_diagnostics(np.zeros(2, dtype=np.float32), neighbors, 1, 3, 73)
            errors.append(result["anchor_mse"])
        self.assertGreater(errors[1], 100 * errors[0])


if __name__ == "__main__":
    unittest.main()
