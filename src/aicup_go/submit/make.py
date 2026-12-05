"""Produce an upload file: run a method on the official test files and validate the result.

Weights must come from role ``final`` (``--rehearsal``: any role, on bench files); the inputs and
scores are checked first and the file gets its name only after validation (manifest, ledger).

    PYTHONHASHSEED=0 uv run --locked python -m aicup_go.submit.make --task player --version <v> \\
        --test-dir <official files> --method assign-player --params <json> --repeat
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.bench.layout import candidates_file, player_test_file, rank_test_file
from aicup_go.bench.scoring import LEVELS, player_question_score, rank_question_score
from aicup_go.common.repro import env_snapshot, require_hash_seed, seed_everything
from aicup_go.common.runs import check_clean, sha256_file, write_json
from aicup_go.submit.checks import (
    hd_problems,
    pool_problems,
    reading_problems,
    structure_problems,
)
from aicup_go.submit.formats import (
    POOLS,
    CandidateGame,
    Question,
    read_candidates,
    read_questions,
    write_player_submission,
    write_rank_submission,
)
from aicup_go.submit.validate import validate_player_submission, validate_rank_submission

LEDGER_COLUMNS = ["version", "created", "method", "commit", "sha256", "uploaded", "note"]


def check_scores(name: str, ids: Sequence[str], expected_ids: Sequence[str], scores,
                 columns: int, probabilities: bool) -> None:
    """A pool's scores before any answer is chosen: the file's questions, the expected shape,
    finite values (and valid level probabilities when ``probabilities``)."""
    a = np.asarray(scores, dtype=np.float64)
    if sorted(ids) != sorted(expected_ids):
        raise ValueError(f"{name}: scores for other questions than the file's")
    if a.shape != (len(expected_ids), columns):
        raise ValueError(f"{name}: scores of shape {a.shape}, expected "
                         f"{(len(expected_ids), columns)}")
    bad = ~np.isfinite(a).all(axis=1)
    if bad.any():
        raise ValueError(f"{name}: {int(bad.sum())} questions with non-finite scores")
    if probabilities and ((a < 0).any() or (a.sum(axis=1) <= 0).any()):
        raise ValueError(f"{name}: negative or all-zero level probabilities")


def predictions(method, task: str, questions: Mapping[str, list[Question]],
                candidates: Mapping[str, list[CandidateGame]], decision: str = "expected"
                ) -> dict[str, object]:
    """Top-5 candidates (``player``) or a level (``rank``) per question id; the method sees one
    pool at a time."""
    from aicup_go.bench.run import to_predictions
    from aicup_go.rank.decision import choose_level

    preds: dict[str, object] = {}
    for pool in POOLS:
        inp = EpisodeInput({pool: questions[pool]},
                           {pool: candidates[pool]} if task == "player" else {})
        res = method.predict(inp)
        if set(res) != {pool}:
            raise ValueError(f"{method.name} returned pools {sorted(res)} for pool {pool}")
        want = [q.question_id for q in questions[pool]]
        if task == "rank":
            check_scores(f"{method.name} {pool}", res[pool][0], want, res[pool][1], len(LEVELS),
                         True)
        else:
            check_scores(f"{method.name} {pool}", res[pool][1], want, res[pool][2],
                         len(res[pool][0]), False)
        if task == "rank" and decision == "expected":
            qids, p = res[pool]
            preds.update({q: LEVELS[j] for q, j in zip(qids, choose_level(np.asarray(p)))})
        else:
            preds.update(to_predictions(task, {pool: res[pool]}))
    return preds


def write_submission(path: Path, task: str, preds: Mapping[str, object],
                     order: Sequence[str]) -> None:
    if task == "player":
        write_player_submission(path, preds, order)
    else:
        write_rank_submission(path, preds, order)


def score_against(path: Path, task: str, answers_dir: Path) -> float:
    """Mean official score of an upload file against a bench episode's answers."""
    truth = {}
    for pool in POOLS:
        tag = "public" if pool == "pub" else "private"
        with open(answers_dir / "answers" / f"{task}_{tag}.csv", newline="",
                  encoding="utf-8") as f:
            truth.update({r["question_id"]: r["answer"] for r in csv.DictReader(f)})
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if task == "player":
        s = [player_question_score(truth[r["question_id"]],
                                   [r[f"top_{i}"] for i in range(1, 6)]) for r in rows]
    else:
        s = [rank_question_score(truth[r["question_id"]], r["pred_rank"]) for r in rows]
    return float(np.mean(s))


def append_ledger(out_root: Path, task: str, row: Mapping[str, str]) -> None:
    ledger = out_root / task / "ledger.csv"
    new = not ledger.exists()
    with open(ledger, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_COLUMNS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow(row)


def input_files(args: argparse.Namespace) -> dict[str, Path]:
    d = Path(args.test_dir) if args.test_dir else None
    files = {}
    for pool in POOLS:
        name = player_test_file(pool) if args.task == "player" else rank_test_file(pool)
        files[f"questions_{pool}"] = Path(getattr(args, f"questions_{pool}") or d / name)
        if args.task == "player":
            files[f"candidates_{pool}"] = Path(getattr(args, f"candidates_{pool}")
                                               or d / candidates_file(pool))
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise SystemExit(f"missing input files: {missing}")
    return files


def cache_problems(params: Mapping[str, object], runs: Path) -> list[str]:
    """The test caches named in a method's parameters must be reproducible and complete."""
    names: list[str] = []

    def walk(x: object) -> None:
        if isinstance(x, Mapping):
            for k, v in x.items():
                if k == "exam_cache":
                    names.extend([v] if isinstance(v, str) else list(v))
                else:
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(params)
    out = []
    for name in sorted(set(names)):
        summary = runs / Path(name).name / "summary.json"
        if not summary.exists():
            out.append(f"{name}: no summary.json under {runs}")
            continue
        s = json.loads(summary.read_text(encoding="utf-8"))
        if s.get("reproducible") is not True:
            out.append(f"{name}: not built in reproducible mode")
        if s.get("failed", 0):
            out.append(f"{name}: {s['failed']} games failed")
    return out


def build_method(args: argparse.Namespace):
    from aicup_go.bench.roles import load_role
    from aicup_go.bench.run import TRAINED, check_checkpoint_role, method_registry

    registry = method_registry()
    if args.method not in registry:
        raise SystemExit(f"unknown method {args.method!r}")
    if args.method in TRAINED and not args.checkpoint:
        raise SystemExit("--checkpoint is required for trained methods")
    meta = None
    if args.checkpoint:
        try:
            meta = check_checkpoint_role(args.checkpoint, "final")
        except SystemExit:
            if not args.rehearsal:
                raise
            meta = json.loads((Path(args.checkpoint).parent / "summary.json")
                              .read_text(encoding="utf-8"))
    # fusion members are checked against role final, or not at all in rehearsals
    method = registry[args.method](argparse.Namespace(
        params=args.params, checkpoint=args.checkpoint, layer="dev", runs=args.runs,
        role="any" if args.rehearsal else "final"))
    if getattr(method, "needs_training_data", False):
        _, corpus, mask = load_role(args.config, args.data, args.fit_role)
        method.fit(corpus, mask)
    return method, meta


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", required=True, choices=["player", "rank"])
    ap.add_argument("--version", required=True, help="the upload's version, vX.Y.Z")
    ap.add_argument("--method", required=True)
    ap.add_argument("--params", help="method settings as JSON")
    ap.add_argument("--checkpoint")
    ap.add_argument("--decision", default="expected", choices=["expected", "argmax"])
    ap.add_argument("--test-dir", help="folder with the official file names")
    for pool in POOLS:
        ap.add_argument(f"--questions-{pool}")
        ap.add_argument(f"--candidates-{pool}")
    ap.add_argument("--out-root", default="submissions")
    ap.add_argument("--note", default="")
    ap.add_argument("--repeat", action="store_true", help="predict twice, require same bytes")
    ap.add_argument("--rehearsal", action="store_true",
                    help="allow weights of any role; never write the ledger")
    ap.add_argument("--answers-dir", help="bench episode folder: score the file (rehearsals)")
    ap.add_argument("--fit-role", default="final",
                    help="role the methods are fitted on; another role only in rehearsals")
    ap.add_argument("--config", default="configs/bench/v1.toml")
    ap.add_argument("--data", default="data/raw/v1.0/training")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--no-structure-check", action="store_true",
                    help="toy files only: do not require the official shape (recorded)")
    ap.add_argument("--shape", default="v1", choices=["v1", "v2"],
                    help="player only: v2 is the added set of 11-08 after submit.v2 relabel")
    args = ap.parse_args(argv)
    if args.shape != "v1" and args.task != "player":
        raise SystemExit("--shape v2 is the player task's added set")
    require_hash_seed()
    state = check_clean(args.allow_dirty)
    seed_everything(0, deterministic=True)  # before any CUDA work
    if args.answers_dir and not args.rehearsal:
        raise SystemExit("--answers-dir is only for rehearsals on bench episodes")
    if args.fit_role != "final" and not args.rehearsal:
        raise SystemExit("upload files are fitted on role final; --fit-role is for rehearsals")
    out_dir = Path(args.out_root) / args.task / args.version
    out = out_dir / f"{args.task}_{args.version}.csv"
    if out.exists():
        raise SystemExit(f"{out} exists: every produced file gets a new version")
    files = input_files(args)
    questions = {pool: read_questions(files[f"questions_{pool}"]) for pool in POOLS}
    candidates = ({pool: read_candidates(files[f"candidates_{pool}"]) for pool in POOLS}
                  if args.task == "player" else {pool: [] for pool in POOLS})
    order = [q.question_id for pool in POOLS for q in questions[pool]]
    problems = pool_problems(questions, candidates) + hd_problems(questions, candidates)
    if problems:
        raise SystemExit(f"input files: {problems}")
    shape = (structure_problems(args.task, questions, candidates, args.shape)
             + reading_problems(questions, candidates))
    if shape and not (args.rehearsal or args.no_structure_check):
        raise SystemExit(f"input files: {shape}")
    for x in shape:
        print(f"warning (not enforced): {x}")

    t0 = time.time()
    method, meta = build_method(args)
    caches = cache_problems(method.params(), Path(args.runs))
    if caches and not args.rehearsal:
        raise SystemExit(f"test caches: {caches}")
    for x in caches:
        print(f"warning (rehearsal): {x}")
    preds = predictions(method, args.task, questions, candidates, args.decision)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f".{out.name}.partial"  # the real name only after every check
    try:
        write_submission(tmp, args.task, preds, order)
        seconds = time.time() - t0
        all_q = [q for pool in POOLS for q in questions[pool]]
        if args.task == "player":
            pools = {pool: {g.player_id for g in candidates[pool]} for pool in POOLS}
            errors = validate_player_submission(tmp, all_q, pools)
        else:
            errors = validate_rank_submission(tmp, all_q)
        if errors:
            raise SystemExit(f"{out} failed validation: {errors[:5]}")
        digest = sha256_file(tmp)
        params = method.params()
        del method  # the repeat builds every member again: free the first copy (memory)
        gc.collect()
        repeat = None
        if args.repeat:
            again = out_dir / ".repeat.partial"
            method2, _ = build_method(args)
            write_submission(again, args.task,
                             predictions(method2, args.task, questions, candidates,
                                         args.decision), order)
            repeat = sha256_file(again) == digest
            again.unlink()
            if not repeat:
                raise SystemExit("a second prediction gave a different file: not reproducible")
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
        if out_dir.exists() and not any(out_dir.iterdir()):
            out_dir.rmdir()
    answered_d = sum(v == "D" for v in preds.values()) if args.task == "rank" else None
    manifest = {
        "version": args.version, "task": args.task, "file": out.name, "sha256": digest,
        "rows": len(order), "method": args.method, "params": params,
        "decision": args.decision if args.task == "rank" else None,
        "checkpoint": args.checkpoint,
        "checkpoint_sha256": sha256_file(args.checkpoint) if args.checkpoint else None,
        "weights_role": meta.get("role") if meta else None, "fit_role": args.fit_role,
        "rehearsal": args.rehearsal,
        "inputs": {k: {"path": str(p), "sha256": sha256_file(p)} for k, p in files.items()},
        "repeat_identical": repeat, "seconds": round(seconds, 1), "note": args.note,
        "input checks not enforced": shape, "structure check skipped": args.no_structure_check,
        "shape": args.shape,
        "test cache warnings": caches, "answered D": answered_d,
        "git": state, "env": env_snapshot(),
    }
    if args.answers_dir:
        manifest["rehearsal_score"] = round(score_against(out, args.task,
                                                          Path(args.answers_dir)), 4)
    write_json(out_dir / "manifest.json", manifest)
    if not args.rehearsal:
        append_ledger(Path(args.out_root), args.task, {
            "version": args.version, "created": manifest["env"]["time"], "method": args.method,
            "commit": (state.get("commit") or "")[:7], "sha256": digest, "uploaded": "", "note": args.note})
    if answered_d is not None:
        print(f"{answered_d} of {len(order)} questions answered D")
    print(f"wrote {out} ({len(order)} rows, sha256 {digest[:12]}, {seconds:.0f} s)"
          + (f", rehearsal score {manifest['rehearsal_score']}" if args.answers_dir else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
