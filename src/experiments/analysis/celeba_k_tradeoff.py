"""Fixed-d CelebA k sweep: resample PCA stability, held-out fit, certification.

Reconstruction error is a local-fit proxy, not measured manifold curvature bias.
Run via server_scripts/submit_celeba_k_tradeoff.sh; see docs/celeba_k_tradeoff.md.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def subspace_instability(a, b):
    """Mean squared sine of principal angles, invariant to signs/axis rotations."""
    singular = np.linalg.svd(a.T @ b, compute_uv=False)
    return float(np.mean(1.0 - np.clip(singular, 0.0, 1.0) ** 2))


def geometry_diagnostics(anchor, neighbors, dimension, repeats, seed):
    from src.smoothing.pca import fit_local_pca

    if not 1 <= dimension < len(neighbors) or repeats < 2:
        raise ValueError("Require 1 <= dimension < neighborhood size and repeats >= 2")
    sample_size = int(0.9 * len(neighbors))
    if dimension >= sample_size:
        raise ValueError("PCA dimension must be smaller than the 90% resample size")
    rng = np.random.default_rng(seed)

    def fit(values):
        # Fix solver randomness so variation reflects resampling, not solver seeds.
        state = np.random.get_state()
        try:
            np.random.seed(seed)
            return fit_local_pca(values, n_components=dimension)
        finally:
            np.random.set_state(state)

    reference = fit(neighbors)
    def reconstruct(pca):
        centered = anchor - pca.mean
        return pca.mean + (centered @ pca.evecs) @ pca.evecs.T

    reference_error = float(np.mean((anchor - reconstruct(reference)) ** 2))
    instability, errors, reconstructions = [], [], []
    for _ in range(repeats):
        ids = rng.choice(len(neighbors), size=sample_size, replace=False)
        pca = fit(neighbors[ids])
        instability.append(subspace_instability(reference.evecs, pca.evecs))
        reconstruction = reconstruct(pca).astype(np.float64)
        reconstructions.append(reconstruction)
        errors.append(float(np.mean((anchor - reconstruction) ** 2)))
    reconstructions = np.asarray(reconstructions)
    mean_reconstruction = reconstructions.mean(axis=0)
    return {
        "resample_size": sample_size,
        "anchor_mse": reference_error,
        "subspace_instability": float(np.mean(instability)),
        "resample_instability": instability,
        "resample_anchor_mse": errors,
        "resample_mean_reconstruction_mse": float(np.mean((anchor - mean_reconstruction) ** 2)),
        "resample_reconstruction_variance": float(np.mean((reconstructions - mean_reconstruction) ** 2)),
        "neighbor_rms_distance": float(np.sqrt(np.mean((neighbors - anchor) ** 2))),
        "eigenvalues": reference.evals.tolist(),
    }


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def report(root, dimension):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    geometry = {}
    settings = None
    for folder in sorted((root / "geometry").glob(f"knn_*_pca_{dimension}")):
        manifest = json.loads((folder / "manifest.json").read_text())
        manifest["config"]["smoothing"].pop("knn_k", None)
        manifest["config"]["output"].pop("ablation_variant", None)
        if settings is not None and settings != manifest:
            raise ValueError("Cannot compare k runs with different study settings")
        settings = manifest
        rows = [json.loads(p.read_text()) for p in sorted(folder.glob("sample_*.json"))]
        if rows:
            geometry[rows[0]["knn_k"]] = {r["image_path"]: r for r in rows}
    if len(geometry) < 2:
        raise ValueError("Need geometry results for at least two k values")
    # Pair by image identity, never by coincidentally matching row numbers.
    common = set.intersection(*(set(rows) for rows in geometry.values()))
    if not common:
        raise ValueError("No shared geometry anchors")
    ks = sorted(geometry)
    print(f"Reporting available k values {ks}, with {len(common)} shared geometry images")
    rows_out = []
    fig, axes = plt.subplots(1, 4, figsize=(17, 4), constrained_layout=True)
    for ax, field, title in zip(axes[:2], ["subspace_instability", "anchor_mse"],
                               ["PCA subspace instability", "Held-out reconstruction MSE\n(local-fit proxy)"]):
        means, sems = [], []
        for k in ks:
            values = np.array([geometry[k][p][field] for p in sorted(common)])
            means.append(values.mean())
            sems.append(values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0)
        ax.errorbar(ks, means, yerr=sems, marker="o", capsize=3)
        ax.set_title(title)
        ax.set_ylabel("Mean ± SEM across matched images")

    for sigma_dir in sorted((root / "certification" / "smile_classification" / "celeba" /
                             "certify" / "pixel_manifold" / "ablation").glob("sigma_*")):
        by_k = {}
        for k in ks:
            path = sigma_dir / "local_size_fixed_dim" / f"knn_{k}_pca_{dimension}" / "results.csv"
            if path.exists():
                by_k[k] = {r["image_path"]: r for r in read_csv(path)}
        if set(by_k) != set(ks):
            print(f"Skipping incomplete certification curve: {sigma_dir.name}", flush=True)
            continue
        paired = common.intersection(*(set(v) for v in by_k.values()))
        if not paired:
            continue
        accuracies, radii = [], []
        for k in ks:
            records = [by_k[k][p] for p in sorted(paired)]
            accuracy = np.mean([r["certified_correct"].lower() == "true" for r in records])
            # Zero for incorrect/abstained samples, avoiding survivor-only averages.
            radius = np.mean([float(r["radius"]) if r["certified_correct"].lower() == "true" else 0.0
                              for r in records])
            accuracies.append(accuracy)
            radii.append(radius)
            rows_out.append({"sigma": sigma_dir.name, "knn_k": k, "pca_dim": dimension,
                             "n_matched": len(paired), "certified_accuracy": accuracy,
                             "mean_correct_radius_zero_filled": radius,
                             **{field: float(np.mean([geometry[k][p][field] for p in paired]))
                                for field in ["subspace_instability", "anchor_mse"]}})
        axes[2].plot(ks, accuracies, "o-", label=f"{sigma_dir.name} (n={len(paired)})")
        axes[3].plot(ks, radii, "o-", label=sigma_dir.name)
    axes[2].set_title("Certified accuracy on matched images")
    axes[2].set_ylim(0, 1)
    axes[3].set_title("Mean correct certificate radius\n(incorrect/abstained = 0)")
    if rows_out:
        axes[2].legend(fontsize=7)
        with (root / f"summary_d{dimension}.csv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows_out[0]))
            writer.writeheader()
            writer.writerows(rows_out)
    else:
        for ax in axes[2:]:
            ax.text(.5, .5, "Certification results pending", transform=ax.transAxes, ha="center")
    for ax in axes:
        ax.set_xlabel("Neighborhood size k")
        ax.set_xscale("log")
        ax.grid(alpha=.2)
    fig.suptitle(f"CelebA: fixed PCA dimension d={dimension}; geometry n={len(common)}")
    for suffix in ["png", "pdf"]:
        fig.savefig(root / f"tradeoff_d{dimension}.{suffix}", dpi=200)
    plt.close(fig)
    print(f"Saved report in {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("src/configs/experiments/certify_celeba_pixel_k_tradeoff.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/celeba_k_tradeoff"))
    parser.add_argument("--knn-k", type=int, default=128)
    parser.add_argument("--pca-dim", type=int, default=100)
    parser.add_argument("--resample-repeats", "--bootstrap-repeats", dest="resample_repeats", type=int, default=10,
                        help="Number of 90%% subsamples without replacement (legacy alias: --bootstrap-repeats)")
    parser.add_argument("--diagnostic-samples", type=int, default=20)
    parser.add_argument("--stage", choices=["all", "geometry", "certify", "plot"], default="all")
    args = parser.parse_args()
    if args.stage == "plot":
        report(args.output_dir, args.pca_dim)
        return
    if int(0.9 * args.knn_k) <= args.pca_dim or args.pca_dim < 1 or args.resample_repeats < 2 or args.diagnostic_samples < 1:
        parser.error("Require floor(0.9*k) > d >= 1, resample-repeats >= 2, diagnostic-samples >= 1")

    from dataclasses import asdict
    import yaml
    from PIL import Image
    from torchvision import transforms
    from src.experiments.certify.celeba import (
        CertifyPaths, get_train_test_samples, get_ood_test_samples,
        load_or_build_pixel_index, run_certification_multi_sigma,
    )
    from src.configs.certify_celeba_io import load_certify_config
    from src.smoothing.manifold import ManifoldSmoother

    cfg = load_certify_config(args.config)
    if cfg.dataset.name.lower() != "celeba" or cfg.dataset.ood_attribute or cfg.smoothing.mode != "pixel" or not cfg.smoothing.use_manifold:
        raise ValueError("This study requires non-OOD CelebA pixel manifold configuration")
    raw = yaml.safe_load(args.config.read_text())
    sigmas = raw["smoothing"].get("sigma_values", [cfg.smoothing.sigma])
    cfg.smoothing.knn_k, cfg.smoothing.pca_dim = args.knn_k, args.pca_dim
    cfg.output.ablation_study = "local_size_fixed_dim"
    cfg.output.ablation_variant = f"knn_{args.knn_k}_pca_{args.pca_dim}"
    # Preserve the existing train index location, but isolate all new results.
    source_paths = CertifyPaths.from_config(cfg)
    cfg.output.output_dir = str(args.output_dir / "certification")
    folder = args.output_dir / "geometry" / cfg.output.ablation_variant
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {"config": asdict(cfg), "sigmas": sigmas,
                "resample_repeats": args.resample_repeats,
                "diagnostic_samples": args.diagnostic_samples,
                "method_version": 2, "resampling": "90_percent_without_replacement"}
    manifest_path = folder / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Study settings changed. Use a new --output-dir to avoid mixing results.")
    manifest_path.write_text(json.dumps(manifest, indent=2))

    # The standard runner derives its index path from output_dir. Link the shared
    # index into the isolated result tree rather than rebuilding the large index.
    target_paths = CertifyPaths.from_config(cfg)
    target_index = target_paths.pixel_index_dir
    target_index.parent.mkdir(parents=True, exist_ok=True)
    if not (source_paths.pixel_index_dir / "index.ann").is_file():
        raise FileNotFoundError(f"Build the train pixel index first: {source_paths.pixel_index_dir}")
    try:
        target_index.symlink_to(source_paths.pixel_index_dir.resolve(), target_is_directory=True)
    except FileExistsError:
        if target_index.resolve() != source_paths.pixel_index_dir.resolve():
            raise ValueError(f"Unexpected index at {target_index}")

    if args.stage in ("all", "geometry"):
        train, test = get_train_test_samples(cfg)
        anchors = get_ood_test_samples(cfg, test)[:args.diagnostic_samples]
        index = load_or_build_pixel_index(train, cfg.model.input_size, source_paths.pixel_index_dir,
                                         cfg.index.n_trees, metric=cfg.index.metric)
        transform = transforms.Compose([transforms.Resize((cfg.model.input_size, cfg.model.input_size)), transforms.ToTensor()])
        smoother = ManifoldSmoother(sigma=1, index=index, knn_k=args.knn_k, pca_dim=args.pca_dim)
        for idx, (image_path, label) in enumerate(anchors):
            destination = folder / f"sample_{idx:04d}.json"
            if destination.exists():
                if json.loads(destination.read_text())["image_path"] != str(image_path):
                    raise ValueError("Anchor identity changed on resume")
                continue
            with Image.open(image_path) as image:
                anchor = transform(image.convert("RGB")).numpy().reshape(-1)
            neighbors = smoother._get_neighbors(anchor)
            if len(neighbors) != args.knn_k:
                raise ValueError("Index returned fewer than k neighbors")
            values = geometry_diagnostics(anchor, neighbors, args.pca_dim, args.resample_repeats, cfg.seed + idx)
            values.update(idx=idx, image_path=str(image_path), label=int(label), knn_k=args.knn_k, pca_dim=args.pca_dim)
            temporary = destination.with_suffix(".tmp")
            temporary.write_text(json.dumps(values, indent=2))
            temporary.replace(destination)
            print(f"Geometry k={args.knn_k}: {idx + 1}/{len(anchors)}", flush=True)
    if args.stage in ("all", "certify"):
        run_certification_multi_sigma(cfg, sigmas)


if __name__ == "__main__":
    main()
