"""Tests for seed planning, isolation, random streams and cross-run statistics."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from src.experiments import seed_ablation as planner
from src.experiments.seed_utils import seed_mode_dir, reset_seed_stream
from src.experiments.analysis.seed_ablation_results import read_runs, summarize_runs, plot_summary


class SeedTests(unittest.TestCase):
    def test_fixed_subset_and_unchanged_main_config(self):
        raw = {"seed": 73, "dataset": {"subset_size": 100, "split_seed": 73}, "output": {}}
        original = deepcopy(raw)
        for seed in planner.SEEDS:
            cfg = planner.seed_config(raw, seed, "classification")
            self.assertEqual(cfg["dataset"]["subset_seed"], 73)
            self.assertEqual(cfg["seed"], seed)
        self.assertEqual(raw, original)

    def test_paths_keep_legacy_default(self):
        self.assertEqual(seed_mode_dir("output/mode", False, 5), Path("output/mode"))
        self.assertEqual(seed_mode_dir("output/mode", True, 5), Path("output/mode/ablation/seed/seed5"))

    def test_plan_skips_baseline_and_completed_runs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "main.yaml"
            raw = {"seed": 73, "dataset": {"name": "CelebA", "subset_size": 100},
                   "output": {"output_dir": str(root / "output")},
                   "smoothing": {"mode": "pixel", "use_manifold": True, "sigma": .1,
                                 "sigma_values": [.1, .2], "n_samples": 100}}
            source.write_text(yaml.safe_dump(raw))
            args = SimpleNamespace(family="classification", dataset="all", space="pixel",
                                   seeds=planner.SEEDS, skip_seeds=[73], sigmas=None)
            done = seed_mode_dir(planner.mode_dir(raw, "classification"), True, 5) / "sigma_0_10"
            done.mkdir(parents=True)
            (done / "metrics.json").write_text("{}")
            run_dir = root / "plan"
            run_dir.mkdir()
            with patch.object(planner, "CATALOG", [("classification", "celeba", "pixel", "main.yaml")]), patch.object(planner, "CONFIG_DIR", root):
                tasks = planner.create_plan(args, run_dir)
            self.assertEqual({t["seed"] for t in tasks}, {5, 53, 13, 42})
            self.assertEqual(next(t for t in tasks if t["seed"] == 5)["sigmas"], [.2])
            self.assertEqual(len({t["config"] for t in tasks}), 4)
            self.assertEqual(yaml.safe_load(source.read_text()), raw)

    def test_random_stream_independent_of_skipped_work(self):
        reset_seed_stream(5, 7, .2)
        expected = np.random.normal(size=10)
        reset_seed_stream(5, 1, .5)
        np.random.normal(size=300)
        reset_seed_stream(5, 7, .2)
        np.testing.assert_array_equal(expected, np.random.normal(size=10))
        reset_seed_stream(53, 7, .2)
        self.assertFalse(np.array_equal(expected, np.random.normal(size=10)))

    def test_statistics_are_over_seeds_not_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for seed, value in [(73, .2), (5, .6)]:
                p = root / f"smile_classification/celeba/certify/pixel_isotropic/ablation/seed/seed{seed}/sigma_0_10"
                p.mkdir(parents=True)
                (p / "metrics.json").write_text(json.dumps({"seed": seed, "smoothing": {"sigma": .1, "n_samples": 100},
                                                           "certified_accuracy": value, "std_radius": 10000}))
            runs, issues = read_runs(root, [73, 5])
            self.assertTrue(issues.empty)
            summary = summarize_runs(runs, [73, 5])
            row = summary[summary.metric == "certified_accuracy"].iloc[0]
            self.assertAlmostEqual(row["mean"], .4)
            self.assertAlmostEqual(row["std"], np.std([.2, .6], ddof=1))
            self.assertTrue(row["complete"])
            incomplete = summarize_runs(runs, planner.SEEDS)
            self.assertFalse(incomplete["complete"].any())
            changed = runs.copy()
            changed.loc[changed.seed == 5, "signature"] = "different_evaluation_samples"
            self.assertTrue(summarize_runs(changed, [73, 5])["mean"].isna().all())
            single = summarize_runs(runs[runs.seed == 73], [73, 5])
            self.assertTrue(single["std"].isna().all())
            import matplotlib.pyplot as plt
            figures = plot_summary(summary, root / "figures")
            self.assertTrue(list((root / "figures").glob("*.pdf")))
            for figure in figures:
                plt.close(figure)

    def test_rococo_applies_and_records_seed(self):
        import sys
        import torch
        from src.configs.rococo_clip_schema import RoCoCoConfig
        from src.experiments.eval import rococo_clip_eval as runner
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "image_embeddings.pt").touch()
            cfg = RoCoCoConfig(embedding_cache_dir=str(root), seed=5, seed_ablation=True)
            cfg.smoothing.mode = "isotropic"
            cfg.annotation_files = ["danger.json"]
            captured = []
            def smooth(*args):
                value = np.random.normal(size=(2, 4))
                captured.append(value.copy())
                return value
            with patch.object(runner.torch, "load", return_value={"embeddings": torch.zeros(2, 4), "image_ids": [0, 1]}), \
                 patch.object(runner, "RoCoCoDataset"), \
                 patch.object(runner, "get_smoothed_embeddings", side_effect=smooth), \
                 patch.object(runner, "evaluate_on_annotation", return_value={"R@1": 50.}), \
                 patch.dict(sys.modules, {"src.experiments.eval.rococo_viz": SimpleNamespace(run_viz=lambda *a, **k: None)}):
                cfg.output_dir = str(root / "first")
                cfg.smoothing.sigma_values = [.1, .2]
                runner.run_evaluation(cfg)
                cfg.output_dir = str(root / "second")
                cfg.smoothing.sigma_values = [.2]
                runner.run_evaluation(cfg)
            np.testing.assert_array_equal(captured[1], captured[2])
            saved = root / "second/isotropic/ablation/seed/seed5/sigma_0_20/danger_metrics.json"
            self.assertEqual(json.loads(saved.read_text())["seed"], 5)

    def test_empty_notebook_and_wrong_seed_folder(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            empty, issues = read_runs(root)
            self.assertTrue(empty.empty)
            self.assertEqual(plot_summary(summarize_runs(empty), root / "plots", complete_only=True), [])
            p = root / "rococo/isotropic/ablation/seed/seed5/sigma_0_10"
            p.mkdir(parents=True)
            (p / "danger_metrics.json").write_text(json.dumps({"seed": 73}))
            runs, issues = read_runs(root)
            self.assertTrue(runs.empty)
            self.assertEqual(len(issues), 1)


if __name__ == "__main__":
    unittest.main()
