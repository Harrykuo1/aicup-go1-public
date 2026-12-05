"""Run directories: id, metadata and checkpoint hashes."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from aicup_go.common.repro import env_snapshot, git_state

TAIWAN = timezone(timedelta(hours=8))


def new_run_dir(root: str | Path, task: str, slug: str) -> Path:
    stamp = datetime.now(TAIWAN).strftime("%Y%m%d-%H%M%S")
    path = Path(root) / f"{stamp}_{task}_{slug}"
    path.mkdir(parents=True)
    return path


def check_clean(allow_dirty: bool) -> dict[str, object]:
    state = git_state()
    if state["dirty"] and not allow_dirty:
        raise SystemExit("uncommitted changes to tracked files; commit first")
    return state


def write_json(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_run_meta(run_dir: Path, args: dict[str, object], state: dict[str, object]) -> None:
    write_json(run_dir / "run.json", {"args": args, "git": state, "env": env_snapshot(),
                                      "official": not state["dirty"]})


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
