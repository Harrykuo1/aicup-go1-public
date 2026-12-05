"""Turn official test files back before any member reads them (some members read orientation).

``habit --role final`` builds the usual-orientation habit (``common.orientation``) from the
training data; ``turn --mode file`` turns every game by the file's most common usual symmetry,
``--mode games`` each game to its usual orientation. A pool's query and candidate files are
turned together; both SGF readers must agree before and after; ``turnback.json`` records each
file's mode, symmetry and SHA-256s.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from aicup_go.common.moves import game_points, readings_differ
from aicup_go.common.orientation import Habit, build_habit, turn_sgf, usual_symmetry
from aicup_go.common.repro import derive_seed, git_state, require_hash_seed
from aicup_go.common.runs import check_clean, new_run_dir, sha256_file, write_json
from aicup_go.common.symmetry import apply_symmetry
from aicup_go.submit.formats import (
    CANDIDATE_COLUMNS,
    CandidateGame,
    FormatError,
    Question,
    player_pool,
    question_pool,
    read_candidates,
    read_questions,
    write_candidates,
    write_questions,
)

HABIT_GAMES, HABIT_PLIES = 100_000, 4


def file_symmetry(sgfs: Sequence[str], habit: Habit) -> tuple[int, float]:
    """The most common usual symmetry over the games, and the share of games it holds."""
    got = Counter(usual_symmetry(game_points(s)[1], habit) for s in sgfs)
    s, n = min(got.items(), key=lambda kv: (-kv[1], kv[0]))
    return s, n / len(sgfs)


def file_kind(path: Path) -> str:
    """``questions`` or ``candidates``, from the header's column names (not their positions)."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        header = set(next(csv.reader(f), []))
    if set(CANDIDATE_COLUMNS) <= header:
        return "candidates"
    if {"question_id", "num_games", "sgf_1", "color_1"} <= header:
        return "questions"
    raise SystemExit(f"{path.name}: neither a test file nor a candidate file (columns)")


def read_items(path: Path) -> tuple[str, list, list[str], str]:
    """The file's kind, its rows, its records in row order and its pool."""
    kind = file_kind(path)
    try:
        if kind == "questions":
            items: list = read_questions(path)
            sgfs = [s for q in items for s in q.sgfs]
            pools = {question_pool(q.question_id) for q in items}
        else:
            items = read_candidates(path)
            sgfs = [g.sgf for g in items]
            pools = {player_pool(g.player_id) for g in items}
    except FormatError as exc:
        raise SystemExit(f"{path.name}: {exc}") from exc
    if len(pools) != 1:
        raise SystemExit(f"{path.name}: ids from {sorted(pools) or 'no'} pools")
    return kind, items, sgfs, pools.pop()


def _check_readings(name: str, sgfs: Sequence[str], when: str) -> None:
    bad = [(i, d) for i, d in enumerate(map(readings_differ, sgfs)) if d]
    if bad:
        i, d = bad[0]
        raise SystemExit(f"{name}: {len(bad)} records read differently by the two readers "
                         f"{when} turning (record {i + 1}: {d})")


def turn_file(src: Path, dst: Path, mode: str, habit: Habit) -> dict[str, object]:
    kind, items, sgfs, pool = read_items(src)
    _check_readings(src.name, sgfs, "before")
    info: dict[str, object] = {"file": src.name, "kind": kind, "pool": pool, "mode": mode,
                               "games": len(sgfs), "sha256 before": sha256_file(src)}
    if mode == "file":
        s, share = file_symmetry(sgfs, habit)
        info |= {"symmetry": s, "share": round(share, 4)}
        if share < 0.5:
            raise SystemExit(f"{src.name}: the most common symmetry holds {share:.2f} of the "
                             "games; the file was not turned as a whole (use --mode games)")
        sym = {x: s for x in sgfs}
    else:
        sym = {x: usual_symmetry(game_points(x)[1], habit) for x in sgfs}
        info["turned games"] = sum(sym[x] != 0 for x in sgfs)

    def turn(sgf: str) -> str:
        return turn_sgf(sgf, sym[sgf])
    if kind == "questions":
        out: list = [Question(q.question_id, tuple(turn(x) for x in q.sgfs), q.colors)
                     for q in items]
        write_questions(dst, out)
        turned = [s for q in out for s in q.sgfs]
    else:
        out = [CandidateGame(g.game_id, g.player_id, turn(g.sgf), g.color) for g in items]
        write_candidates(dst, out)
        turned = [g.sgf for g in out]
    _check_readings(src.name, turned, "after")
    for i, (a, b) in enumerate(zip(sgfs, turned)):
        (ca, pa), (cb, pb) = game_points(a), game_points(b)
        if not (np.array_equal(ca, cb) and np.array_equal(apply_symmetry(pa, sym[a]), pb)):
            raise SystemExit(f"{src.name}: record {i + 1} was not turned move for move")
    info["sha256 after"] = sha256_file(dst)
    return info


def check_set(task: str, kinds: dict[Path, tuple[str, str]]) -> None:
    """Refuse a set of files that would leave a pool's queries and candidates apart."""
    if task == "rank":
        if any(k != "questions" for k, _ in kinds.values()):
            raise SystemExit("rank: only test files (question_id, sgf_i, color_i) are turned")
        return
    for pool in sorted({p for _, p in kinds.values()}):
        got = sorted(k for k, p in kinds.values() if p == pool)
        if got != ["candidates", "questions"]:
            raise SystemExit(f"player pool {pool}: got {got}; a pool's test file and candidate "
                             "file are turned together")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("habit", help="the habit table from a role's training games")
    h.add_argument("--role", default="final")
    h.add_argument("--config", default="configs/bench/v1.toml")
    h.add_argument("--data", default="data/raw/v1.0/training")
    h.add_argument("--runs", default="runs")
    t = sub.add_parser("turn", help="turned-back copies of test files")
    t.add_argument("--task", required=True, choices=("player", "rank"))
    t.add_argument("--mode", required=True, choices=("file", "games"))
    t.add_argument("--habit", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--allow-dirty", action="store_true")
    t.add_argument("files", nargs="+")
    args = ap.parse_args(argv)
    require_hash_seed()
    if args.cmd == "habit":
        from aicup_go.bench.roles import load_role  # the training data only for this command
        _, corpus, mask = load_role(args.config, args.data, args.role)
        rng = np.random.default_rng(derive_seed(0, "a0142-habit"))
        rows = np.sort(rng.permutation(np.flatnonzero(mask))[:HABIT_GAMES])
        habit = build_habit((corpus.sgf[r] for r in rows), HABIT_PLIES)
        run = new_run_dir(args.runs, "rank", f"habit-{args.role}-p{HABIT_PLIES}")
        habit.save(run / "habit.npz")
        write_json(run / "summary.json", {"run_id": run.name, "role": args.role,
                                          "games": len(rows), "plies": HABIT_PLIES,
                                          "seed": "a0142-habit", "git": git_state(),
                                          "habit_sha256": sha256_file(run / "habit.npz")})
        print(run / "habit.npz")
        return 0
    state = check_clean(args.allow_dirty)
    habit = Habit.load(args.habit)
    out = Path(args.out)
    srcs = [Path(f) for f in args.files]
    if len({p.name for p in srcs}) != len(srcs):
        raise SystemExit("two input files share a name")
    for src in srcs:
        if (out / src.name).exists():
            raise SystemExit(f"{out / src.name} exists: --out must not hold these files")
    kinds = {src: read_items(src)[::3] for src in srcs}
    check_set(args.task, kinds)
    out.mkdir(parents=True, exist_ok=True)
    rec = {"habit": args.habit, "habit_sha256": sha256_file(Path(args.habit)), "files": []}
    if (out / "turnback.json").exists():  # another task's files turned earlier into this folder
        old = json.loads((out / "turnback.json").read_text(encoding="utf-8"))
        if old["habit_sha256"] != rec["habit_sha256"]:
            raise SystemExit(f"{out} holds files turned with another habit table")
        rec["files"] = old["files"]
    stage = out / f".staging-{os.getpid()}"
    stage.mkdir()
    try:
        done = [turn_file(src, stage / src.name, args.mode, habit) for src in srcs]
        for src in srcs:  # every file done: only then move the copies into --out
            os.replace(stage / src.name, out / src.name)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    for d in done:
        d["task"] = args.task
    rec["files"] += done
    rec.setdefault("git", []).append(state)  # one entry per call, untracked files included
    write_json(out / "turnback.json", rec)
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
