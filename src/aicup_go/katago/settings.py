"""The settings a KataGo or Human SL cache was built with, and a check that a training cache and
a test cache agree (another network, komi, history or profile order would change the answers
without any error). Only fields that change what is read are compared: engine build, network
SHA-256, rules, komi, ``history``, half precision, and for Human SL the model, profile order and
move limit; ``reproducible`` is checked by ``submit.make``.
"""

from __future__ import annotations

import json
from pathlib import Path

SETTINGS = ("engine_zip_sha256", "rules", "komi", "history", "fp16", "net", "model_sha256",
            "profiles", "max_moves")
DEFAULTS = {"history": False}


def cache_settings(run_dir: str | Path) -> dict[str, object]:
    s = json.loads((Path(run_dir) / "summary.json").read_text(encoding="utf-8"))
    out = {k: s[k] if k in s else DEFAULTS[k] for k in SETTINGS if k in s or k in DEFAULTS}
    if "net" in s:
        out["net_sha256"] = s["nets"][s["net"]]
    return out


def cache_pair_problems(train_dir: str | Path, exam_dir: str | Path) -> list[str]:
    a, b = cache_settings(train_dir), cache_settings(exam_dir)
    return [f"{k}: training cache {a.get(k)!r}, test cache {b.get(k)!r}"
            for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]


def check_cache_pair(train_dir: str | Path, exam_dir: str | Path) -> None:
    problems = cache_pair_problems(train_dir, exam_dir)
    if problems:
        raise ValueError(f"{Path(train_dir).name} and {Path(exam_dir).name} were built with "
                         f"different settings: {problems}")
