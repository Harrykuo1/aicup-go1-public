"""Training that can stop and continue.

``batch_indices`` (stream "2"): batch ``j`` has its own generator, so the stream is the same for
any number of loader workers and restarts at any step. ``Checkpoint``: an atomic ``resume.pt``
every ``every`` steps; the trainer exits with ``PAUSED`` after ``max_minutes`` or when the yield
file exists, and continues with ``--resume <run dir>``. A resume requires the same commit,
arguments, host, GPU, software (``check_resume``) and training data (``Checkpoint.bind``).
"""

from __future__ import annotations

import json
import os
import random
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np

PAUSED = 3
SEGMENT_OPTIONS = ("resume", "max_minutes", "yield_file", "allow_dirty")


def batch_indices(start: int, steps: int, worker: int, workers: int) -> Iterable[int]:
    return range(start + worker, steps, max(workers, 1))


def add_arguments(ap) -> None:
    ap.add_argument("--stream", type=int, default=1, choices=(1, 2),
                    help="2: one generator per batch (needed to checkpoint and resume)")
    ap.add_argument("--checkpoint-every", type=int, default=0,
                    help="steps between resume checkpoints (0: none)")
    ap.add_argument("--max-minutes", type=float, default=0.0,
                    help="pause at the first checkpoint after this many minutes (0: never)")
    ap.add_argument("--yield-file", default="runs/YIELD",
                    help="pause at the next checkpoint when this file exists")
    ap.add_argument("--resume", default="", help="continue this run directory")


def validate_arguments(args) -> None:
    if (args.checkpoint_every or args.resume) and args.stream != 2:
        raise SystemExit("checkpoints and --resume need --stream 2")


ENV_KEYS = ("host", "python", "numpy", "torch", "cuda", "cudnn")


def same_machine(old: dict, new: dict) -> list[str]:
    """The environment facts (``repro.env_snapshot``) that differ; GPUs compared by name."""
    out = [k for k in ENV_KEYS if k in old and old.get(k) != new.get(k)]
    if "gpus" in old:
        names = lambda env: [g.split(",")[0].strip() for g in env.get("gpus") or []]
        if names(old) != names(new):
            out.append("gpus")
    return out


def check_resume(run: Path, args: dict, state: dict, env: dict | None = None) -> None:
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    if meta["git"]["commit"] != state["commit"]:
        raise SystemExit(f"{run} started at commit {meta['git']['commit'][:7]}; "
                         f"this is {state['commit'][:7]}: resume with the same commit")
    if meta["git"].get("dirty") is False and state.get("dirty"):
        raise SystemExit(f"{run} started clean: resume without uncommitted changes")
    if env is not None and "env" in meta:
        diff = same_machine(meta["env"], env)
        if diff:
            raise SystemExit(f"{run} started on another machine or software: {diff}")
    old = {k: v for k, v in meta["args"].items() if k not in SEGMENT_OPTIONS}
    new = {k: v for k, v in args.items() if k not in SEGMENT_OPTIONS}
    if old != new:
        diff = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        raise SystemExit(f"{run} started with other arguments: {diff}")
    if (run / "final_model.pth").exists():
        raise SystemExit(f"{run} is finished")
    if not (run / "resume.pt").exists():
        raise SystemExit(f"{run} has no resume.pt")


class Checkpoint:
    def __init__(self, run: Path, every: int, max_minutes: float, yield_file: str,
                 bind: dict | None = None) -> None:
        self.run, self.every, self.max_minutes = run, every, max_minutes
        self.yield_file = Path(yield_file) if yield_file else None
        self.bind = dict(bind or {})
        self.t0 = time.time()

    def due(self, step: int, steps: int) -> bool:
        return bool(self.every) and step % self.every == 0 and step < steps

    def stop_requested(self) -> str:
        if self.yield_file is not None and self.yield_file.exists():
            return f"yield file {self.yield_file}"
        if self.max_minutes and (time.time() - self.t0) / 60 >= self.max_minutes:
            return f"segment budget {self.max_minutes} minutes"
        return ""

    def save(self, **state) -> None:
        import torch

        state["bind"] = self.bind
        state["rng"] = {"python": random.getstate(), "numpy": np.random.get_state(),
                        "torch": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available()
                        else []}
        tmp = self.run / "resume.pt.tmp"
        torch.save(state, tmp)
        os.replace(tmp, self.run / "resume.pt")

    def load(self) -> dict:
        import torch

        state = torch.load(self.run / "resume.pt", weights_only=False)
        saved = state.pop("bind", None)
        if saved is not None and self.bind and saved != self.bind:
            diff = sorted(k for k in set(saved) | set(self.bind) if saved.get(k) != self.bind.get(k))
            raise SystemExit(f"{self.run}: saved with other training data: {diff}")
        rng = state.pop("rng")
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
        return state

    def log_segment(self, start: int, end: int, reason: str, commit: str) -> None:
        path = self.run / "segments.json"
        seg = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        seg.append({"start_step": start, "end_step": end, "stopped": reason, "commit": commit,
                    "minutes": round((time.time() - self.t0) / 60, 2)})
        path.write_text(json.dumps(seg, indent=2) + "\n", encoding="utf-8")


def loader_generator(seed: int, stream: int):
    """A DataLoader generator of its own for stream 2 (``None`` keeps stream 1 as it was)."""
    if stream != 2:
        return None
    import torch

    from aicup_go.common.repro import derive_seed

    return torch.Generator().manual_seed(derive_seed(seed, "loader") % (2**63))


def fingerprint(items: Iterable[str]) -> str:
    import hashlib

    return hashlib.sha256("\n".join(items).encode()).hexdigest()
