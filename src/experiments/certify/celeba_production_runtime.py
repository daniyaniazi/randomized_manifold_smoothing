"""Run one-image K/m ablations through the ordinary CelebA pipeline."""
import argparse
import json
import os
from pathlib import Path
import time

from src.experiments.certify.celeba_runtime import CONFIG_DIR, sweep_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task-index', type=int, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--pca-backend', choices=['sklearn', 'numpy_cpu', 'torch_cpu'], default='sklearn')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    settings = sweep_settings()
    if not 0 <= args.task_index < len(settings):
        parser.error('task-index outside the ablation grid')
    study, k, m = settings[args.task_index]
    from src.configs.certify_celeba_io import load_certify_config, save_certify_config
    cfg = load_certify_config(CONFIG_DIR / 'certify_celeba_pixel.yaml')
    cfg.dataset.subset_size = 1
    cfg.smoothing.sigma = 0.1
    cfg.smoothing.sigma_values = [0.1]
    cfg.smoothing.n0_samples = 30
    cfg.smoothing.n_samples = 100
    cfg.smoothing.knn_k = k
    cfg.smoothing.pca_dim = m
    cfg.checkpoint.resume = False
    cfg.output.seed_ablation = False
    suffix = '' if args.pca_backend == 'sklearn' else f'_{args.pca_backend}'
    cfg.output.ablation_study = f'production_runtime_{args.run_id}{suffix}'
    cfg.output.ablation_variant = f'{study}_k{k}_m{m}'
    if args.dry_run:
        print(json.dumps({'study': study, 'K': k, 'm': m, 'images': 1, 'n0': 30,
                          'n': 100, 'sigma': 0.1, 'pca_backend': args.pca_backend, 'visualizations': cfg.output.save_visualizations}))
        return
    import torch
    from src.experiments.certify.celeba import CertifyPaths, run_certification
    if not torch.cuda.is_available():
        raise RuntimeError('GPU allocation required')
    paths = CertifyPaths.from_config(cfg)
    paths.experiment_dir.mkdir(parents=True, exist_ok=True)
    if (paths.experiment_dir / 'runtime_per_sample.csv').exists():
        raise FileExistsError(paths.experiment_dir)
    save_certify_config(cfg, paths.experiment_dir / 'config.yaml')
    from src.experiments.certify.production_runtime import production_pca_backend
    # Select the backend before starting the pipeline timer; no numerical warmup.
    with production_pca_backend(args.pca_backend):
        torch.cuda.synchronize()
        start = time.perf_counter()
        run_certification(cfg, profile_runtime=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    info = {'pipeline_wall_clock_seconds': elapsed,
            'scope': 'run_certification including model/index loading, per-image work and final outputs; excludes Python imports and launcher setup',
            'protocol': 'production_single_image_v2_pre_certification_geometry', 'warmup': False,
            'gpu': torch.cuda.get_device_name(), 'hostname': os.uname().nodename,
            'slurm_job_id': os.getenv('SLURM_JOB_ID'), 'pca_backend': args.pca_backend,
            'torch_cpu_threads': torch.get_num_threads(),
            'thread_env': {key: os.getenv(key) for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')},
            'pca_solver': 'auto' if args.pca_backend == 'sklearn' else 'full_svd', 'study': study, 'K': k, 'm': m}
    (paths.experiment_dir / 'runtime_invocation.json').write_text(json.dumps(info, indent=2))
    print(f'Per-image runtime: {paths.experiment_dir / "runtime_per_sample.csv"}', flush=True)
    print(json.dumps(info), flush=True)


if __name__ == '__main__':
    main()
