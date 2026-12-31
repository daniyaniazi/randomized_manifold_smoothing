"""Read seed-isolated results and compute sample SD across run-level metrics."""
from __future__ import annotations

import csv
from hashlib import sha256
import json
from pathlib import Path
from math import lgamma, log, pi

import numpy as np
import pandas as pd
import yaml

EXPECTED_SEEDS = [73, 5, 53, 13, 42]
GROUPS = ["family", "dataset", "mode", "annotation", "sigma", "n_samples", "n0_samples",
          "metric", "volume_dimension"]
COLUMNS = GROUPS + ["seed", "value", "path", "signature", "provenance"]


def read_runs(output_root, expected_seeds=EXPECTED_SEEDS):
    output_root = Path(output_root)
    patterns = [
        ("classification", "smile_classification/*/certify/*/ablation/seed/seed*/sigma_*/metrics.json"),
        ("classification", "smile_classification/*/certify_ood/*/*/ablation/seed/seed*/sigma_*/metrics.json"),
        ("segmentation", "segmentation/*/certify/*/ablation/seed/seed*/sigma_*/metrics.json"),
        ("rococo", "rococo/*/ablation/seed/seed*/sigma_*/*_metrics.json"),
    ]
    rows, issues = [], []
    for family, pattern in patterns:
        for path in sorted(output_root.glob(pattern)):
            try:
                seed_dir = path.parent.parent
                seed = int(seed_dir.name.removeprefix("seed"))
                if seed not in expected_seeds:
                    continue
                data = json.loads(path.read_text())
                config_path = path.parent / "config.yaml"
                cfg = yaml.safe_load(config_path.read_text()) if config_path.exists() else {}
                cfg = cfg or {}
                recorded_seed = data.get("seed", cfg.get("seed"))
                if recorded_seed is not None and int(recorded_seed) != seed:
                    raise ValueError(f"Folder seed {seed} differs from recorded seed {recorded_seed}")
                smoothing = {**cfg.get("smoothing", {}), **data.get("smoothing", {})}
                sigma = float(smoothing.get("sigma", path.parent.name.removeprefix("sigma_").replace("_", ".")))
                mode = seed_dir.parent.parent.parent.name
                # Derive identity from actual folder, not stale output_dir in copied metrics.
                relative = path.relative_to(output_root).parts
                dataset = relative[1] if family != "rococo" else "rococo"
                if "certify_ood" in relative:
                    dataset += "/ood_" + relative[relative.index("certify_ood") + 1]
                annotation = data.get("ann_stem", "")
                protocol = data.get("rng_protocol")
                provenance = "recorded_rng" if protocol and protocol != "legacy" else "legacy_config_seed"
                if family == "rococo" and not protocol:
                    provenance = "unverified_legacy_seed"
                elif recorded_seed is None:
                    provenance = "unverified_legacy_seed"

                csv_path = path.parent / "results.csv"
                sample_ids = None
                per_sample = []
                if csv_path.exists() and family != "rococo":
                    with csv_path.open() as handle:
                        per_sample = list(csv.DictReader(handle))
                    sample_ids = sorted(r.get("image_path", r.get("image_id", "")) for r in per_sample)
                # Compare scientific settings, not runtime or output paths. Prefer
                # realized image identities over seed metadata when old configs lack it.
                model = cfg.get("model", {})
                signature = {
                    "model": model.get("checkpoint_path", data.get("classifier", data.get("model", {})).get("checkpoint")),
                    "clip_model": cfg.get("clip_model", data.get("clip_model")),
                    "input_size": model.get("input_size", data.get("classifier", {}).get("input_size")),
                    "samples": sample_ids,
                    "sample_count": data.get("total_test_samples", data.get("n_images")),
                    "split_seed": cfg.get("dataset", {}).get("split_seed", data.get("dataset_info", {}).get("split_seed", 73)),
                    "alpha_conf": cfg.get("alpha_conf", smoothing.get("alpha_conf", .001)),
                    "smoothing": {key: smoothing.get(key, default) for key, default in {
                        "knn_k": 500, "pca_dim": None, "eps_eig": 1e-6,
                        "scale_noise": True, "tau": None,
                    }.items()},
                }
                signature_hash = sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
                identity = {"family": family, "dataset": dataset, "mode": mode,
                            "annotation": annotation, "sigma": sigma, "seed": seed,
                            "n_samples": smoothing.get("n_samples"),
                            "n0_samples": smoothing.get("n0_samples", 0),
                            "path": str(path), "signature": signature_hash, "provenance": provenance}
                if family == "classification":
                    metrics = {key: data.get(key) for key in ["certified_accuracy", "abstain_rate", "mean_radius"]}
                    if per_sample:
                        metrics["mean_radius_zero_filled"] = float(np.mean([float(r["radius"]) for r in per_sample]))
                elif family == "segmentation":
                    metrics = {"certified_accuracy": data.get("mean_certified_pixel_acc"),
                               "abstain_rate": data.get("mean_abstain_rate"),
                               "mean_radius": data.get("certified_radius"),
                               "certified_miou": data.get("mean_certified_miou")}
                else:
                    # RoCoCo is retrieval evaluation: percentages, not certificates.
                    metrics = {key: data.get(key) for key in ["R@1", "R@5", "R@10", "RSMS"]}
                for metric, value in metrics.items():
                    rows.append({**identity, "metric": metric, "value": value, "volume_dimension": "not_applicable"})
                if family == "classification":
                    volume = data.get("volume") or {}
                    is_mani = "manifold" in mode
                    dimension = volume.get("k_pca" if is_mani else "ambient_D")
                    log_ball = None
                    if dimension is not None and sigma > 0:
                        d = int(dimension)
                        log_ball = d / 2 * log(pi) - lgamma(d / 2 + 1) + d * log(sigma)
                    if is_mani:
                        factor = volume.get("mean_geometry_factor")
                        value = log_ball + float(factor) if log_ball is not None and factor is not None else None
                        metric = "log_volume_sigma_mani_k"
                    else:
                        value = log_ball
                        metric = "log_volume_sigma_iso_D"
                    rows.append({**identity, "metric": metric, "value": value,
                                 "volume_dimension": str(dimension) if dimension is not None else "unknown"})
            except (ValueError, TypeError, KeyError, OSError) as error:
                issues.append({"path": str(path), "issue": str(error)})
    frame = pd.DataFrame(rows, columns=COLUMNS)
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return frame, pd.DataFrame(issues, columns=["path", "issue"])


def summarize_runs(runs, expected_seeds=EXPECTED_SEEDS):
    summaries = []
    if runs.empty:
        return pd.DataFrame(columns=GROUPS + ["mean", "std", "n_seeds", "missing_seeds", "complete", "compatible"])
    for keys, group in runs.groupby(GROUPS, dropna=False, sort=True):
        if group["seed"].duplicated().any():
            raise ValueError(f"Duplicate result for seed and metric: {keys}")
        finite = group.dropna(subset=["value"])
        present = set(finite["seed"])
        compatible = group["signature"].nunique() == 1
        summaries.append({**dict(zip(GROUPS, keys)),
                          "mean": finite["value"].mean() if compatible else np.nan,
                          "std": finite["value"].std(ddof=1) if compatible else np.nan,
                          "n_seeds": len(present),
                          "missing_seeds": ",".join(str(s) for s in expected_seeds if s not in present),
                          "complete": present == set(expected_seeds) and compatible,
                          "compatible": compatible,
                          "provenance": ",".join(sorted(set(group["provenance"]))),
                          "seeds": ",".join(str(s) for s in expected_seeds if s in present)})
    return pd.DataFrame(summaries)


def task_tables(runs, summary, seeds=EXPECTED_SEEDS, complete_only=False):
    """Wide task tables with seed statistics and per-seed sigma-based geometry volumes."""
    tasks = {"celeba": "celeba", "celebahq": "celebahq",
             "segmentation": "celebamaskhq"}
    index = ["sigma", "n_samples", "n0_samples", "annotation"]
    metric_names = {"certified_accuracy": "acc", "abstain_rate": "abstention",
                    "mean_radius": "radius", "certified_miou": "certified_miou"}
    metric_columns = [f"{metric}_{method}_{stat}"
                      for metric in ("acc", "abstention", "radius")
                      for method in ("iso", "mani") for stat in ("mean", "std")]
    coverage_columns = [f"{method}_{field}" for method in ("iso", "mani")
                        for field in ("n_seeds", "missing_seeds")]
    tables = {}
    for task, dataset in tasks.items():
        selected = summary[(summary.dataset == dataset) &
                           (summary.family == ("segmentation" if task == "segmentation" else "classification"))]
        if complete_only:
            selected = selected[selected.complete]
        rows = {}
        for row in selected.itertuples(index=False):
            method = "mani" if "manifold" in row.mode else "iso" if "isotropic" in row.mode else None
            if method is None:
                continue
            key = (row.sigma, row.n_samples, row.n0_samples, row.annotation)
            record = rows.setdefault(key, dict(zip(index, key)))
            if row.metric in metric_names:
                label = f"{metric_names[row.metric]}_{method}"
                record[f"{label}_mean"] = row.mean
                record[f"{label}_std"] = row.std
                record[f"{method}_n_seeds"] = row.n_seeds
                record[f"{method}_missing_seeds"] = row.missing_seeds
        if task != "segmentation":
            volumes = runs[(runs.dataset == dataset) &
                           (runs.metric.isin(["log_volume_sigma_iso_D", "log_volume_sigma_mani_k"]))]
            for row in volumes.itertuples(index=False):
                method = "iso" if row.metric == "log_volume_sigma_iso_D" else "mani"
                if row.seed not in seeds:
                    continue
                key = (row.sigma, row.n_samples, row.n0_samples, row.annotation)
                if key in rows:
                    rows[key][f"log_volume_{method}_seed{row.seed}"] = row.value
                    rows[key][f"volume_{method}_dimension"] = row.volume_dimension
        volume_columns = ([f"log_volume_{method}_seed{seed}"
                           for method in ("iso", "mani") for seed in seeds] +
                          [f"volume_{method}_dimension" for method in ("iso", "mani")]) if task != "segmentation" else []
        miou_columns = [f"certified_miou_{method}_{stat}"
                        for method in ("iso", "mani") for stat in ("mean", "std")] if task == "segmentation" else []
        columns = index + metric_columns + miou_columns + coverage_columns + volume_columns
        table = pd.DataFrame(rows.values()).reindex(columns=columns)
        if not table.empty:
            table = table.sort_values(index).reset_index(drop=True)
        tables[task] = table
    return tables


def latex_task_rows(table, volume_seed=73, task=None):
    """Format 11-column paper rows; segmentation ends with certified mIoU."""
    def number(row, column):
        value = row.get(column, np.nan)
        return float(value) if pd.notna(value) and np.isfinite(value) else None

    def value_sd(row, metric, method, scale=1, digits=2, bold=False):
        mean = number(row, f"{metric}_{method}_mean")
        std = number(row, f"{metric}_{method}_std")
        if mean is None:
            return "--"
        content = f"{mean * scale:.{digits}f}"
        if std is not None:
            content += "{\\scriptstyle\\pm" + f"{std * scale:.{digits}f}" + "}"
        return "$\\mathbf{" + content + "}$" if bold else "$" + content + "$"

    def delta(row, metric, higher_better):
        iso = number(row, f"{metric}_iso_mean")
        mani = number(row, f"{metric}_mani_mean")
        if iso is None or mani is None:
            return "--"
        difference = (mani - iso) * 100
        improved = difference > 0 if higher_better else difference < 0
        arrow = "\\uparrow" if difference > 0 else "\\downarrow" if difference < 0 else "\\rightarrow"
        color = "gaincolor" if improved else "red" if difference else "black"
        return "{\\textcolor{" + color + "}{$" + arrow + f"{abs(difference):.2f}" + "$}}"

    lines = []
    for _, row in table.sort_values("sigma").iterrows():
        acc_iso = number(row, "acc_iso_mean")
        acc_mani = number(row, "acc_mani_mean")
        abst_iso = number(row, "abstention_iso_mean")
        abst_mani = number(row, "abstention_mani_mean")
        fields = [f"{row['sigma']:.2f}",
                  value_sd(row, "acc", "iso", 100),
                  value_sd(row, "acc", "mani", 100, bold=acc_mani is not None and acc_iso is not None and acc_mani > acc_iso),
                  delta(row, "acc", True),
                  value_sd(row, "abstention", "iso", 100),
                  value_sd(row, "abstention", "mani", 100, bold=abst_mani is not None and abst_iso is not None and abst_mani < abst_iso),
                  delta(row, "abstention", False),
                  value_sd(row, "radius", "iso", digits=3),
                  value_sd(row, "radius", "mani", digits=3)]
        for method in ("iso", "mani"):
            if task == "segmentation" or (task is None and "certified_miou_iso_mean" in table.columns):
                fields.append(value_sd(row, "certified_miou", method, digits=3))
            else:
                volume = number(row, f"log_volume_{method}_seed{volume_seed}")
                fields.append(f"${volume:.2f}$" if volume is not None else "--")
        lines.append("\n& ".join(fields) + "\n\\\\")
    return "\n\n".join(lines)


def plot_summary(summary, destination, complete_only=False):
    import matplotlib.pyplot as plt
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    selected = summary.loc[summary["complete"].astype(bool)] if complete_only else summary
    figures = []
    for (family, dataset, annotation, n, n0), group in selected.groupby(
            ["family", "dataset", "annotation", "n_samples", "n0_samples"], dropna=False):
        metrics = ["R@1", "R@5", "R@10", "RSMS"] if family == "rococo" else ["certified_accuracy", "abstain_rate", "mean_radius"]
        fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4), squeeze=False, constrained_layout=True)
        for ax, metric in zip(axes[0], metrics):
            for mode, curve in group[group.metric == metric].groupby("mode"):
                curve = curve.sort_values("sigma")
                valid = curve["mean"].notna()
                curve = curve[valid]
                if curve.empty:
                    continue
                ax.plot(curve.sigma, curve["mean"], "o-", label=f"{mode} (n={curve.n_seeds.min()}–{curve.n_seeds.max()})")
                ax.fill_between(curve.sigma.to_numpy(), (curve["mean"] - curve["std"]).to_numpy(),
                                (curve["mean"] + curve["std"]).to_numpy(), alpha=.18)
            ax.set_title(metric)
            ax.set_xlabel("Noise sigma")
            ax.set_ylabel("Mean ± sample SD across seeds" + (" (%)" if family == "rococo" else ""))
            ax.grid(alpha=.2)
            if ax.lines:
                ax.legend(fontsize=7)
        fig.suptitle(f"{family}: {dataset} {annotation}; MC N={n}, N0={n0}")
        stem = f"{family}_{dataset}_{annotation}_N{n}_N0{n0}".replace("/", "_")
        for suffix in ["png", "pdf"]:
            fig.savefig(destination / f"{stem}.{suffix}", dpi=180)
        figures.append(fig)
    return figures
