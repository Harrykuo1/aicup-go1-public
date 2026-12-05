"""Reproducibility helpers.

Every random source must come from a seed in the run config. Use ``derive_seed`` for
sub-streams (per benchmark episode, per split, per worker) so they never collide.
``PYTHONHASHSEED`` only takes effect at interpreter start, so run entry points must be launched
with it set; ``require_hash_seed`` checks this.
"""

from __future__ import annotations

import hashlib
import os
import platform
import random
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

CUBLAS_WORKSPACE = ":4096:8"


def derive_seed(base: int, *keys: object) -> int:
    """Stable 32-bit seed from a base seed and any keys, e.g. ``derive_seed(7, "bench-v1", 3)``."""
    text = "\x1f".join([str(base), *(str(k) for k in keys)])
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and (if installed) PyTorch; optionally force deterministic kernels.

    Call this before any CUDA work so ``CUBLAS_WORKSPACE_CONFIG`` takes effect.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def new_weights() -> bool:
    """``AICUP_GO_NEW_WEIGHTS=1``：用自己重新訓練的權重與中間結果。"""
    return os.environ.get("AICUP_GO_NEW_WEIGHTS") == "1"


def sha_mismatch(message: str) -> None:
    """寫死的 SHA-256 和檔案不符：平常停下來；``AICUP_GO_NEW_WEIGHTS=1`` 時只印提醒、繼續。"""
    if not new_weights():
        raise SystemExit(message)
    print(f"提醒（AICUP_GO_NEW_WEIGHTS=1，繼續執行）：{message}", file=sys.stderr, flush=True)


def require_hash_seed() -> None:
    """Fail unless the interpreter was started with a fixed ``PYTHONHASHSEED``."""
    value = os.environ.get("PYTHONHASHSEED")
    if value is None or value == "random":
        raise RuntimeError("start runs with PYTHONHASHSEED=0 so set/dict hashing is reproducible")


def _run(cmd: list[str], cwd: Path | None = None) -> str | None:
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def git_state(repo: str | Path = ".") -> dict[str, object]:
    """Commit hash, branch, uncommitted edits to tracked files, and untracked files.

    ``dirty`` only counts tracked files: generated outputs (reports, runs) are untracked and must
    not mark a run as dirty. New untracked source files are listed separately so they are still
    visible.
    """
    repo = Path(repo)
    status = _run(["git", "status", "--porcelain", "--untracked-files=no"], repo)
    untracked = _run(["git", "ls-files", "--others", "--exclude-standard"], repo)
    return {
        "commit": _run(["git", "rev-parse", "HEAD"], repo),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], repo),
        "dirty": None if status is None else bool(status),
        "untracked": None if untracked is None else untracked.splitlines(),
    }


def env_snapshot() -> dict[str, object]:
    """Software and hardware facts to store with every run."""
    snap: dict[str, object] = {
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "cpu_count": os.cpu_count(),
        "env": {k: os.environ.get(k) for k in (
            "PYTHONHASHSEED", "CUBLAS_WORKSPACE_CONFIG", "CUDA_VISIBLE_DEVICES",
            "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
    }
    try:
        import torch
    except ImportError:
        snap["torch"] = None
    else:
        snap["torch"] = torch.__version__
        snap["cuda"] = torch.version.cuda
        snap["cudnn"] = torch.backends.cudnn.version()
        snap["deterministic"] = torch.are_deterministic_algorithms_enabled()
    gpus = _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                 "--format=csv,noheader"])
    snap["gpus"] = gpus.splitlines() if gpus else []
    return snap
