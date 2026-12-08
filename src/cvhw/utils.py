"""Small helpers: paths, seeding, timing, JSON logging."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "splits"
CACHE = Path(os.environ.get("CVHW_CACHE", ROOT / "cache"))
RESULTS = ROOT / "results"


def device() -> torch.device:
    """CUDA only if this torch build has kernels for the GPU (e.g. recent wheels dropped Pascal sm_61)."""
    if torch.cuda.is_available():
        if torch.version.hip:  # ROCm build (AMD GPU): arch list holds gfx names, the wheel only loads on supported GPUs
            return torch.device("cuda")
        major, minor = torch.cuda.get_device_capability(0)
        if f"sm_{major}{minor}" in torch.cuda.get_arch_list():
            return torch.device("cuda")
    return torch.device("cpu")


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def amp_dtype() -> torch.dtype:
    """bf16 on Ampere+ (L4, A100), fp16 on older GPUs (T4).
    Not torch.cuda.is_bf16_supported(): it also counts *emulated* bf16 and returns True on a T4, where bf16
    matmuls then run without tensor cores (we measured ~1 TFLOPS)."""
    if device().type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8:
        return torch.bfloat16
    return torch.float16


def gpu_info() -> dict:
    if device().type != "cuda":
        return {"gpu": "cpu", "torch": str(torch.__version__)}
    return {"gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__)}


def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_default)


def load_json(path: Path):
    with open(path) as f:
        return json.load(f)


def append_jsonl(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(obj, default=_default) + "\n")


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))
