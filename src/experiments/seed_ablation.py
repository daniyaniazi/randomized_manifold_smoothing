"""Create immutable seed-sweep configs and submit the existing evaluation runners."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from uuid import uuid4

import yaml

from src.experiments.seed_utils import seed_mode_dir

ROOT = Path(__file__).resolve().parents[2]
SEEDS = [73, 5, 53, 13, 42]
CONFIG_DIR = Path("src/configs/experiments")
CATALOG = [
    ("classification", "celeba", "pixel", "certify_celeba_isotropic_pixel.yaml"),
    ("classification", "celeba", "pixel", "certify_celeba_pixel.yaml"),
    ("classification", "celebahq", "pixel", "certify_celebahq_isotropic_pixel.yaml"),
    ("classification", "celebahq", "pixel", "certify_celebahq_pixel.yaml"),
    ("classification", "celeba", "latent", "certify_celeba_isotropic_latent_128.yaml"),
    ("classification", "celeba", "latent", "certify_celeba_latent_128.yaml"),
    ("segmentation", "celebamaskhq", "pixel", "certify_celebahq_seg_isotropic.yaml"),
    ("segmentation", "celebamaskhq", "pixel", "certify_celebahq_seg_manifold.yaml"),
    ("rococo", "rococo", "embedding", "rococo_clip_isotropic.yaml"),
    ("rococo", "rococo", "embedding", "rococo_clip_manifold.yaml"),
]


def mode_dir(raw, family):
    if family == "rococo":
        return Path(raw["output_dir"]) / raw["smoothing"]["mode"]
    dataset = raw["dataset"]["name"].lower().replace("-", "").replace("_", "")
    group = "smile_classification" if family == "classification" else "segmentation"
    base = Path(raw["output"]["output_dir"]) / group / dataset
    ood = raw.get("dataset", {}).get("ood_attribute")
    base = base / "certify_ood" / ood.lower() if ood else base / "certify"
    smoothing = raw["smoothing"]
    return base / f"{smoothing.get('mode', 'pixel')}_{'manifold' if smoothing['use_manifold'] else 'isotropic'}"


def seed_config(raw, seed, family):
    cfg = deepcopy(raw)
    if cfg.get("output", {}).get("ablation_study"):
        raise ValueError("Seed sweep accepts main experiments only, not other ablations")
    cfg["seed"] = seed
    if family == "rococo":
        cfg["seed_ablation"] = True
    else:
        cfg.setdefault("output", {})["seed_ablation"] = True
        cfg["output"]["save_results"] = True
        cfg["output"]["save_per_sample"] = True
        cfg.setdefault("checkpoint", {})["resume"] = True
        if family == "classification":
            # Hold evaluation images fixed to the main experiment's selection.
            cfg["dataset"]["subset_seed"] = raw["dataset"].get("subset_seed")
            if cfg["dataset"]["subset_seed"] is None:
                cfg["dataset"]["subset_seed"] = raw.get("seed", 73)
    return cfg


def sigma_tag(sigma):
    return f"sigma_{sigma:.2f}".replace(".", "_")


def create_plan(args, run_dir):
    tasks, copies = [], []
    for family, dataset, space, filename in CATALOG:
        if args.family != "all" and family != args.family:
            continue
        if family == "classification" and (
            args.dataset != "all" and dataset != args.dataset or
            args.space != "all" and space != args.space
        ):
            continue
        source = CONFIG_DIR / filename
        raw = yaml.safe_load(source.read_text())
        smoothing = raw["smoothing"]
        sigmas = args.sigmas or smoothing.get("sigma_values") or [smoothing["sigma"]]
        sigmas = list(dict.fromkeys(float(s) for s in sigmas))
        if any(s <= 0 for s in sigmas) or len({sigma_tag(s) for s in sigmas}) != len(sigmas):
            raise ValueError(f"Invalid or colliding sigma tags in {source}")
        base = mode_dir(raw, family)
        for seed in args.seeds:
            cfg = seed_config(raw, seed, family)
            # All methods use their main config's sigma list, never other ablations.
            cfg["smoothing"]["sigma_values"] = sigmas
            destination = seed_mode_dir(base, True, seed)
            destination.mkdir(parents=True, exist_ok=True)
            if seed in args.skip_seeds:
                copies.append({"family": family, "seed": seed,
                               "source": str(base), "destination": str(destination),
                               "copy": "Copy the matching sigma_* directories, including config.yaml and results files; do not copy index or ablation directories."})
                continue
            # Refuse changed settings in an already started seed experiment.
            settings_path = destination / "seed_config.yaml"
            if settings_path.exists() and yaml.safe_load(settings_path.read_text()) != cfg:
                raise ValueError(f"Settings changed for {destination}; preserve the existing run before starting a different experiment")
            settings_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            config_path = run_dir / f"{source.stem}_seed{seed}.yaml"
            config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            if family == "rococo":
                for sigma in sigmas:
                    for ann in cfg["annotation_files"]:
                        expected = destination / sigma_tag(sigma) / f"{Path(ann).stem}_metrics.json"
                        if not expected.exists():
                            tasks.append({"family": family, "config": str(config_path), "seed": seed,
                                          "sigmas": [sigma], "annotation": ann, "expected": [str(expected)]})
            else:
                pending = [s for s in sigmas if not (destination / sigma_tag(s) / "metrics.json").exists()]
                groups = [[s] for s in pending]
                for values in groups:
                    tasks.append({"family": family, "config": str(config_path), "seed": seed,
                                  "sigmas": values,
                                  "expected": [str(destination / sigma_tag(s) / "metrics.json") for s in values]})
    # Interleave seeds/families/methods so one mode does not consume all slots.
    tasks.sort(key=lambda t: (args.seeds.index(t["seed"]), t["sigmas"][0], t["family"], t["config"], t.get("annotation", "")))
    (run_dir / "tasks.json").write_text(json.dumps(tasks, indent=2))
    (run_dir / "baseline_copy_plan.json").write_text(json.dumps(copies, indent=2))
    return tasks


def run_task(task_file, index):
    tasks = json.loads(task_file.read_text())
    if not 0 <= index < len(tasks):
        raise ValueError("Array index outside task manifest")
    task = tasks[index]
    if all(Path(p).exists() for p in task["expected"]):
        print("SKIP: all task results exist")
        return
    modules = {"classification": "src.experiments.certify.celeba",
               "segmentation": "src.experiments.certify.celebahq_segmentation",
               "rococo": "src.experiments.eval.rococo_clip_eval"}
    command = [sys.executable, "-u", "-m", modules[task["family"]], "--config", task["config"]]
    if task["family"] == "rococo":
        command += ["--ann-file", task["annotation"], "--sigma", str(task["sigmas"][0])]
    else:
        command += ["--sigmas", *map(str, task["sigmas"])]
    print(shlex.join(command), flush=True)
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=["all", "classification", "segmentation", "rococo"], default="all")
    parser.add_argument("--dataset", choices=["all", "celeba", "celebahq"], default="celeba")
    parser.add_argument("--space", choices=["all", "pixel", "latent"], default="pixel")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--skip-seeds", type=int, nargs="*", default=[73])
    parser.add_argument("--sigmas", type=float, nargs="+")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-concurrent", type=int, default=4)
    parser.add_argument("--partition", default="gpu-rtx8000")
    parser.add_argument("--time", default="24:00:00")
    parser.add_argument("--cpus", type=int, default=8)
    parser.add_argument("--mem-per-cpu", default="8G")
    parser.add_argument("--task-file", type=Path)
    parser.add_argument("--task-index", type=int)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.task_file:
        run_task(args.task_file, args.task_index if args.task_index is not None else int(os.environ["SLURM_ARRAY_TASK_ID"]))
        return
    if os.environ.get("SLURM_JOB_ID") and not args.dry_run:
        parser.error("Submission wrapper: run with bash, not sbatch")
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 or s >= 2**32 for s in args.seeds):
        parser.error("Seeds must be distinct integers in [0, 2**32)")
    if args.max_concurrent < 1 or args.cpus < 1:
        parser.error("Concurrency and CPUs must be positive")
    run_dir = ROOT / "output/sweep_configs" / ("seed_ablation_" + datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:8])
    run_dir.mkdir(parents=True)
    (ROOT / "output/slurm").mkdir(parents=True, exist_ok=True)
    tasks = create_plan(args, run_dir)
    print(f"Generated {len(tasks)} tasks. Configs and baseline copy destinations: {run_dir}")
    if not tasks:
        print("Nothing to submit.")
        return
    command = ["sbatch", f"--partition={args.partition}", f"--time={args.time}", "--gres=gpu:1",
               f"--cpus-per-task={args.cpus}", f"--mem-per-cpu={args.mem_per_cpu}",
               f"--array=0-{len(tasks)-1}%{args.max_concurrent}", "--job-name=seed-ablation",
               f"--output={ROOT}/output/slurm/seed-ablation-%A_%a.out",
               f"--error={ROOT}/output/slurm/seed-ablation-%A_%a.err",
               str(ROOT / "server_scripts/run_seed_ablation_task.sh"), str(run_dir / "tasks.json")]
    print(shlex.join(command))
    if not args.dry_run:
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
