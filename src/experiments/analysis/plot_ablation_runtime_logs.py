"""Plot per-image runtime summaries reconstructed from Slurm progress logs."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
CSV_DIR = ROOT / "output/analysis/celeba_all_ablations/csv"
FIG_DIR = ROOT / "output/analysis/celeba_all_ablations/figures"

PLOTS = [
    ("k_auto_pca_per_image_from_logs.csv", "parameter", "K",
     "K, automatic PCA dimension", "runtime_logs_k_auto_pca"),
    ("k_fixed_d100_per_image_from_logs.csv", "knn_k", "K",
     "K, fixed PCA d=100", "runtime_logs_k_fixed_d100"),
    ("pca_dimension_per_image_from_logs.csv", "parameter", "PCA dimension",
     "PCA dimension, K=500", "runtime_logs_pca_dimension"),
]

MONOTONIC_EXAMPLES = [
    ("k_auto_pca_matched_images_from_logs.csv", 10, "K",
     "Single image 10: K, automatic PCA dimension",
     "runtime_logs_k_auto_pca_image10", True),
    ("k_fixed_d100_matched_images_from_logs.csv", 69, "K",
     "Single image 69: K, fixed PCA d=100 (closest observed trend)",
     "runtime_logs_k_fixed_d100_image69", False),
    ("pca_dimension_matched_images_from_logs.csv", 96, "PCA dimension",
     "Single image 96: PCA dimension, K=500",
     "runtime_logs_pca_dimension_image96", True),
]

MC_TEST_PLOTS = [
    ("mc_runtime_per_image_from_logs.csv", "isotropic", "MC estimation samples n",
     "MC sample-size runtime: isotropic", "runtime_logs_mc_isotropic"),
    ("mc_runtime_per_image_from_logs.csv", "manifold", "MC estimation samples n",
     "MC sample-size runtime: manifold", "runtime_logs_mc_manifold"),
    ("test_size_runtime_per_image_from_logs.csv", "isotropic", "Test-set size N",
     "Test-set-size runtime: isotropic", "runtime_logs_test_size_isotropic"),
    ("test_size_runtime_per_image_from_logs.csv", "manifold", "Test-set size N",
     "Test-set-size runtime: manifold", "runtime_logs_test_size_manifold"),
]


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summaries = []
    for filename, parameter, xlabel, title, stem in PLOTS:
        frame = pd.read_csv(CSV_DIR / filename)
        summary = (frame.groupby(parameter)["seconds_for_image"]
                   .agg(["count", "mean", "std"]).reset_index()
                   .rename(columns={parameter: "ablation_value"}))
        summary.insert(0, "ablation", stem)
        summaries.append(summary)

        fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
        positions = np.arange(len(summary))
        ax.errorbar(positions, summary["mean"], yerr=summary["std"],
                    fmt="o-", linewidth=1.8, markersize=6, capsize=5,
                    color="#176b87", ecolor="#c2413b", elinewidth=1.4)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Runtime per evaluated image (seconds)\nmean +/- sample SD")
        ax.set_xticks(positions, summary["ablation_value"].astype(int).astype(str))
        ax.grid(alpha=0.25)
        for suffix in ("png", "pdf"):
            fig.savefig(FIG_DIR / f"{stem}.{suffix}", dpi=200)
        plt.close(fig)

    combined = pd.concat(summaries, ignore_index=True, sort=False)
    combined.to_csv(CSV_DIR / "runtime_logs_mean_std.csv", index=False)

    mc_test_summaries = []
    for filename, smoother, xlabel, title, stem in MC_TEST_PLOTS:
        frame = pd.read_csv(CSV_DIR / filename)
        selected = frame.loc[frame["smoother"].eq(smoother) & frame["complete_run"]]
        summary = (selected.groupby("ablation_value")["seconds_for_image"]
                   .agg(["count", "mean", "std"]).reset_index())
        summary.insert(0, "ablation", stem)
        mc_test_summaries.append(summary)

        fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
        positions = np.arange(len(summary))
        ax.errorbar(positions, summary["mean"], yerr=summary["std"],
                    fmt="o-", linewidth=1.8, markersize=6, capsize=5,
                    color="#176b87", ecolor="#c2413b", elinewidth=1.4)
        ax.set(title=title, xlabel=xlabel,
               ylabel="Runtime per evaluated image (seconds)\nmean +/- sample SD")
        ax.set_xticks(positions, summary["ablation_value"].astype(int).astype(str))
        ax.grid(alpha=0.25)
        for suffix in ("png", "pdf"):
            fig.savefig(FIG_DIR / f"{stem}.{suffix}", dpi=200)
        plt.close(fig)
    pd.concat(mc_test_summaries, ignore_index=True).to_csv(
        CSV_DIR / "runtime_logs_mc_test_size_mean_std.csv", index=False)

    example_rows = []
    for filename, image_number, xlabel, title, stem, require_monotonic in MONOTONIC_EXAMPLES:
        matched = pd.read_csv(CSV_DIR / filename)
        selected = matched.loc[matched["image_number"].eq(image_number)]
        if len(selected) != 1:
            raise ValueError(f"Expected image {image_number} once in {filename}")
        values = selected.drop(columns="image_number").iloc[0]
        parameters = values.index.astype(int)
        runtimes = values.to_numpy(dtype=float)
        if require_monotonic and not (np.diff(runtimes) >= 0).all():
            raise ValueError(f"Image {image_number} is not monotonic in {filename}")

        fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
        positions = np.arange(len(parameters))
        ax.plot(positions, runtimes, "o-", linewidth=1.8, markersize=6,
                color="#176b87")
        ax.set(title=title, xlabel=xlabel,
               ylabel="Runtime for one evaluated image (seconds)")
        ax.set_xticks(positions, parameters.astype(str))
        ax.grid(alpha=0.25)
        for suffix in ("png", "pdf"):
            fig.savefig(FIG_DIR / f"{stem}.{suffix}", dpi=200)
        plt.close(fig)
        example_rows.extend({"ablation": stem, "image_number": image_number,
                             "ablation_value": int(parameter),
                             "seconds_for_image": runtime}
                            for parameter, runtime in zip(parameters, runtimes))
    pd.DataFrame(example_rows).to_csv(
        CSV_DIR / "runtime_logs_monotonic_examples.csv", index=False)

    print(combined.to_string(index=False))
    print(f"Saved plots to {FIG_DIR}")


if __name__ == "__main__":
    main()
