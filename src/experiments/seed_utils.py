"""Opt-in seed-ablation paths and random streams independent of task ordering."""
from hashlib import sha256
from pathlib import Path


def seed_mode_dir(mode_dir, enabled, seed):
    base = Path(mode_dir)
    return base / "ablation" / "seed" / f"seed{int(seed)}" if enabled else base


def stream_seed(seed, sample=0, sigma=None, stage="smoothing"):
    key = f"{int(seed)}|{sample}|{sigma!r}|{stage}"
    return int.from_bytes(sha256(key.encode()).digest()[:4], "little")


def reset_seed_stream(seed, sample=0, sigma=None, stage="smoothing"):
    import random
    import numpy as np
    import torch
    value = stream_seed(seed, sample, sigma, stage)
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
