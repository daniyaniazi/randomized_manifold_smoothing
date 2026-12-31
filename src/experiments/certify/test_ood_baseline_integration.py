import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml
from torchvision import transforms

from src.configs.certify_celeba_io import load_certify_config
from src.configs.certify_celeba_schema import CertifyConfig
from src.experiments.certify import celeba
from src.smoothing.manifold import CachedPCA, ManifoldSmoother
from src.smoothing.pca import LocalPCA
from src.smoothing import ProjectedIsotropicSmoother, MatchedNormProjectedIsotropicSmoother, MatchedNormAmbientIsotropicSmoother


class CertificationIntegrationTests(unittest.TestCase):
    def test_scales_and_separate_output_paths(self):
        class Classifier(torch.nn.Module):
            def forward(self, x):
                return torch.ones((len(x), 1))

        pca = LocalPCA(np.zeros(3), np.array([4., 1.], dtype=np.float32),
                       np.eye(3, dtype=np.float32)[:, :2])
        for cls, scaled, expected in [(ManifoldSmoother, True, .1),
                                      (ManifoldSmoother, False, .2),
                                      (ProjectedIsotropicSmoother, False, .2),
                                      (MatchedNormProjectedIsotropicSmoother, False, .2*np.sqrt(2.5)),
                                      (MatchedNormAmbientIsotropicSmoother, False, .2*np.sqrt(5/3))]:
            sm = cls(.2, None, scale_noise=scaled)
            def sample():
                return torch.full((3, 2, 2), .5)
            sample.cached_pca = CachedPCA(None, pca, None)
            with patch.object(celeba, 'certify_token_from_counts_two_stage_paper') as certify:
                celeba.certify_single_sample(Classifier(), torch.full((3, 2, 2), .5), sm,
                    n_samples=2, n0_samples=1, classifier_transform=transforms.ToTensor(),
                    device=torch.device('cpu'), sigma=.2, sample_fn=sample)
            self.assertAlmostEqual(certify.call_args.kwargs['alpha_noise'], expected)

        cfg = CertifyConfig()
        cfg.smoothing.scale_noise = False
        paths = []
        for projected, matched in [(False, None), (True, None), (False, 'projected'), (False, 'ambient')]:
            cfg.smoothing.projected_isotropic, cfg.smoothing.matched_norm = projected, matched
            paths.append(celeba.CertifyPaths.from_config(cfg).experiment_dir)
        self.assertEqual(len(set(paths)), 4)

    def test_config_preserves_sweep_and_rejects_bad_baselines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.yaml'
            data = {'smoothing': {'sigma_values': [.1, .2], 'projected_isotropic': True, 'scale_noise': False}}
            path.write_text(yaml.safe_dump(data))
            cfg = load_certify_config(path)
            self.assertEqual(cfg.smoothing.sigma_values, [.1, .2])
            self.assertIsInstance(celeba.create_pixel_smoother(cfg, object()), ProjectedIsotropicSmoother)
            data['smoothing']['scale_noise'] = True
            path.write_text(yaml.safe_dump(data))
            with self.assertRaises(ValueError):
                load_certify_config(path)


if __name__ == '__main__':
    unittest.main()
