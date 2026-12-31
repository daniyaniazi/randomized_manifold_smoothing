"""One-image runtime sweep using the production CelebA certification path."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import random
import time

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "experiments"


def sweep_settings():
    """Read the existing ablation grids rather than maintaining another copy."""
    local = yaml.safe_load((CONFIG_DIR / "certify_celeba_pixel_ablation_local_size.yaml").read_text())
    pca = yaml.safe_load((CONFIG_DIR / "certify_celeba_pixel_ablation_pca_dim.yaml").read_text())
    return ([("knn", int(k), 100) for k in local["smoothing"]["knn_values"]]
            + [("pca", 500, int(d)) for d in pca["smoothing"]["pca_dim_values"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pca-backend", choices=("sklearn", "torch_cpu", "torch_gpu", "numpy_cpu"), default="sklearn")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    settings = sweep_settings()
    if args.dry_run:
        print(json.dumps({"samples": 1, "n": 100, "n0": 30, "sigma": 0.1,
                          "settings": settings, "pca_backend": args.pca_backend}, indent=2))
        return

    import numpy as np
    import torch
    from PIL import Image
    from torchvision import transforms
    from src.configs.certify_celeba_io import load_certify_config, save_certify_config
    from src.experiments.certify.celeba import (
        CertifyPaths, build_resnet_classifier, certify_single_sample,
        create_pixel_smoother, get_ood_test_samples, get_train_test_samples,
        load_or_build_pixel_index, resolve_classifier_checkpoint,
    )

    from src.experiments.certify.runtime_inference import TimedClassifier
    from src.indexing.base import query_index
    from src.experiments.certify.runtime_neighbors import timed_neighbors
    from src.smoothing.manifold import CachedPCA
    from src.experiments.certify.runtime_pca_backends import fit_runtime_pca

    if not torch.cuda.is_available():
        raise RuntimeError("Run this benchmark in a GPU allocation; CPU fallback is disabled.")
    device = torch.device("cuda")
    torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS", "8")))
    cfg = load_certify_config(CONFIG_DIR / "certify_celeba_pixel.yaml")
    cfg.dataset.subset_size = 1
    cfg.smoothing.sigma = 0.1
    cfg.smoothing.sigma_values = [0.1]
    cfg.smoothing.n_samples = 100
    cfg.smoothing.n0_samples = 30
    cfg.output.save_visualizations = False
    cfg.checkpoint.enabled = False
    cfg.checkpoint.resume = False
    paths = CertifyPaths.from_config(cfg)
    if not (paths.pixel_index_dir / "index.ann").is_file():
        raise FileNotFoundError(f"Build the existing CelebA pixel index first: {paths.pixel_index_dir}")
    train, test = get_train_test_samples(cfg)
    image_path, label = get_ood_test_samples(cfg, test)[0]
    index_load_start = time.perf_counter()
    index = load_or_build_pixel_index(train, cfg.model.input_size, paths.pixel_index_dir,
                                      cfg.index.n_trees, metric=cfg.index.metric)
    index_load_seconds = time.perf_counter() - index_load_start
    classifier = build_resnet_classifier(name=cfg.model.name, pretrained=False,
        dropout=cfg.model.dropout, num_classes=cfg.model.num_classes).to(device)
    checkpoint = resolve_classifier_checkpoint(cfg)
    weights = torch.load(checkpoint, map_location=device)
    for key in ("model_state_dict", "model_state", "state_dict", "model"):
        if key in weights:
            weights = weights[key]
            break
    classifier.load_state_dict(weights)
    classifier.eval()
    transform = transforms.Compose([transforms.Resize((cfg.model.input_size, cfg.model.input_size)),
                                    transforms.ToTensor()])
    with Image.open(image_path) as img:
        tensor = transform(img.convert("RGB"))
    # Initialize CUDA/model kernels outside measured certification.
    with torch.inference_mode():
        classifier(tensor.unsqueeze(0).to(device))
    torch.cuda.synchronize(device)
    if args.pca_backend != "sklearn":
        # Initialize the selected decomposition library on a small matrix.
        warm = np.random.default_rng(73).normal(size=(16, 32)).astype(np.float32)
        fit_runtime_pca(warm, 8, cfg.smoothing.eps_eig, args.pca_backend)
    out = args.output_dir or Path("output/runtime/celeba") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=True)
    save_certify_config(cfg, out / "base_config.yaml")
    csv_path = out / ("runtime.csv" if args.pca_backend == "sklearn" else f"runtime_{args.pca_backend}.csv")
    metadata = {"pca_backend": args.pca_backend,
                "index_load_seconds": index_load_seconds,
                "ann_warmup": {"queries": 1, "requested_neighbors": max(k for _, k, _ in settings) + 1, "timed": False, "fetch_vectors": False},
                "pca_solver": "auto" if args.pca_backend == "sklearn" else ("qr_full_svd" if args.pca_backend == "torch_gpu" else "full_svd"),
                "cuda_svd_driver": "gesvd" if args.pca_backend == "torch_gpu" else None,
                "dtype": "float32", "torch_cpu_threads": torch.get_num_threads(),"image_path": str(image_path), "label": int(label), "seed": cfg.seed,
                "checkpoint": checkpoint, "gpu": torch.cuda.get_device_name(device),
                "torch": torch.__version__, "numpy": np.__version__,
                "omp_num_threads": os.getenv("OMP_NUM_THREADS"), "settings": settings,
                "timing_protocol": "per_image_wall_and_forward_v6",
                "timing": "Index opening recorded once in metadata. One untimed maximum-K ANN query precedes the sweep. Per-query ANN search and vector fetch/materialization recorded separately; either may incur disk/page faults. PCA fit uses materialized neighbors. Certification total = PCA fit + n0/n sampling, inference and certificate; excludes retrieval, GPU transfers, loading, warmup and output writing. GPU PCA output returns to CPU for the unchanged sampling path.",
                "wall_clock_scope": "From image open/transform through neighbor retrieval, PCA, transfers, sampling, inference and certificate; excludes shared setup, warmup and result writing. Includes instrumentation overhead.",
                "inference_scope": "Synchronized classifier forward calls only; excludes preprocessing, input transfers, sigmoid/counting and certificate calculation. Included within mc_certify_seconds, not additive.",
                "slurm_job_id": os.getenv("SLURM_JOB_ID"), "hostname": os.uname().nodename,
                "repeats": 1}
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    # Warm search only, with the same K+1 convention as measured retrieval.
    # Do not fetch vectors or include this first access in any timing column.
    anchor = tensor.numpy().flatten().astype(np.float32)
    warmup_k = max(k for _, k, _ in settings) + 1
    print(f"Warming ANN query with {warmup_k} neighbors (untimed)...", flush=True)
    query_index(index=index, k=warmup_k, vector=anchor)
    print("ANN query warmup complete.", flush=True)
    timed_classifier = TimedClassifier(classifier, device).eval()
    with csv_path.open("x", newline="") as handle:
        writer = None
        for study, k, d in settings:
            random.seed(cfg.seed)
            np.random.seed(cfg.seed)
            torch.manual_seed(cfg.seed)
            cfg.smoothing.knn_k, cfg.smoothing.pca_dim = k, d
            smoother = create_pixel_smoother(cfg, index)
            print(f"Starting {study}: K={k}, PCA={d}", flush=True)
            timed_classifier.reset_timing()
            torch.cuda.synchronize(device)
            image_start = time.perf_counter()
            with Image.open(image_path) as img:
                tensor = transform(img.convert("RGB"))
            anchor = tensor.numpy().flatten().astype(np.float32)
            image_load_seconds = time.perf_counter() - image_start
            neighbors, ann_query_seconds, fetch_seconds = timed_neighbors(index, anchor, k)
            retrieval_seconds = ann_query_seconds + fetch_seconds
            if args.pca_backend == "sklearn":
                pca_start = time.perf_counter()
                pca = smoother._fit_pca(neighbors)
                pca_seconds = time.perf_counter() - pca_start
                input_transfer = output_transfer = 0.0
            else:
                pca, pca_seconds, input_transfer, output_transfer = fit_runtime_pca(
                    neighbors, d, cfg.smoothing.eps_eig, args.pca_backend)
            cached = CachedPCA(anchor=anchor, pca=pca, neighbors=neighbors)

            def sample_fn():
                noisy = smoother.sample_from_cached(cached)
                return torch.from_numpy(noisy.reshape(tensor.shape)).float()

            torch.cuda.synchronize(device)
            prepared = time.perf_counter()
            cert, _ = certify_single_sample(classifier=timed_classifier, img_tensor=tensor,
                smoother=smoother, n_samples=100, n0_samples=30,
                classifier_transform=transform, device=device, alpha_conf=cfg.alpha_conf,
                sigma=cfg.smoothing.sigma, sample_fn=sample_fn, collect_n_samples=False)
            torch.cuda.synchronize(device)
            end = time.perf_counter()
            row = {"pca_backend": args.pca_backend, "pca_solver": metadata["pca_solver"], "study": study, "knn_k": k, "pca_dim": d, "n_samples": 100,
                   "n0_samples": 30, "sigma": cfg.smoothing.sigma,
                   "image_load_preprocess_seconds": image_load_seconds,
                   "wall_clock_seconds": end - image_start,
                   "classifier_inference_seconds": timed_classifier.inference_seconds,
                   "classifier_forward_calls": timed_classifier.forward_calls,
                   "images_classified": timed_classifier.images_classified,
                   "mc_non_inference_seconds": end - prepared - timed_classifier.inference_seconds,
                   "ann_query_seconds": ann_query_seconds,
                   "neighbor_vector_fetch_seconds": fetch_seconds,
                   "neighbor_retrieval_seconds": retrieval_seconds, "pca_seconds": pca_seconds,
                   "gpu_input_transfer_seconds": input_transfer,
                   "gpu_output_transfer_seconds": output_transfer,
                   "mc_certify_seconds": end - prepared,
                   "certification_seconds": pca_seconds + end - prepared, "pred": int(cert.pred),
                   "radius": float(cert.radius), "abstained": bool(cert.abstained)}
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            handle.flush()
            print(json.dumps(row), flush=True)
            del sample_fn, smoother, cached, pca, neighbors
    print(f"Runtime results: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
