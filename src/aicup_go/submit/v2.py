"""The v2 player test set (``README_player_identification_v2.md``): relabel and combine.

It holds the original 800 questions and an added 800 (``pub2_`` / ``priv2_``: 1, 2, 3 or 5 query
games, 600 candidates x 10 games). ``relabel`` writes the added set under the original file names
and ids (``pub2_q_0001`` -> ``pub_q_v2-0001``) so ``submit.make`` can run on it; ``combine``
maps the ids back, joins both sets in the sample's order and validates all 1,600 rows.
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from aicup_go.bench.layout import FILE_TAG, candidates_file, player_test_file
from aicup_go.common.runs import sha256_file, write_json
from aicup_go.submit.formats import (
    PLAYER_SUBMISSION_COLUMNS,
    POOLS,
    CandidateGame,
    FormatError,
    Question,
    read_candidates,
    read_player_submission,
    read_questions,
    write_candidates,
    write_player_submission,
    write_questions,
)

SETS = ("pub", "priv", "pub2", "priv2")  # the sample upload's order
SAMPLE = "sample_submission_player_v2.csv"
_ADDED = re.compile(r"^(pub|priv)2_([qpg])_(.+)$")
_RELABELED = re.compile(r"^(pub|priv)_([qpg])_v2-(.+)$")


def set_files(test_dir: Path, name: str) -> tuple[Path, Path]:
    """Question and candidate files of one of ``SETS``."""
    base, added = name.rstrip("2"), name.endswith("2")
    tag = FILE_TAG[base]
    if added:
        return (test_dir / f"player_identification_test2_{tag}.csv",
                test_dir / f"player_identification_candidates2_{tag}.csv")
    return test_dir / player_test_file(base), test_dir / candidates_file(base)


def relabeled(x: str, pool: str, kind: str) -> str:
    m = _ADDED.match(x)
    if not m or m[1] != pool or m[2] != kind:
        raise FormatError(f"{x!r} is not a {pool}2_{kind}_ id")
    return f"{m[1]}_{m[2]}_v2-{m[3]}"


def official(x: str) -> str:
    m = _RELABELED.match(x)
    if not m:
        raise FormatError(f"{x!r} is not a relabeled id")
    return f"{m[1]}2_{m[2]}_{m[3]}"


def relabel(test_dir: Path, out: Path) -> dict[str, int]:
    out.mkdir(parents=True, exist_ok=False)
    counts = {}
    for pool in POOLS:
        qf, cf = set_files(test_dir, pool + "2")
        qs = read_questions(qf)
        cs = read_candidates(cf)
        write_questions(out / player_test_file(pool),
                        [Question(relabeled(q.question_id, pool, "q"), q.sgfs, q.colors)
                         for q in qs])
        write_candidates(out / candidates_file(pool),
                         [CandidateGame(relabeled(g.game_id, pool, "g"),
                                        relabeled(g.player_id, pool, "p"), g.sgf, g.color)
                          for g in cs])
        counts[f"{pool}2 questions"], counts[f"{pool}2 candidate games"] = len(qs), len(cs)
    return counts


def validate(path: Path, questions: Mapping[str, Sequence[Question]],
             candidates: Mapping[str, set[str]], sample_ids: Sequence[str]) -> list[str]:
    """Every problem of a 1,600-row upload (README v2: a missing set makes it invalid)."""
    try:
        rows = read_player_submission(path)
    except FormatError as exc:
        return [str(exc)]
    errors = []
    with open(path, newline="", encoding="utf-8") as f:
        widths = Counter(len(r) for r in csv.reader(f))
    if set(widths) != {len(PLAYER_SUBMISSION_COLUMNS)}:
        errors.append(f"lines with a wrong number of fields: {dict(widths)}")
    expected = [q.question_id for s in SETS for q in questions[s]]
    ids = Counter(q for q, _ in rows)
    if len(rows) != len(expected) or set(ids) != set(expected) or max(ids.values()) > 1:
        errors.append(f"{len(rows)} rows for {len(expected)} questions: missing "
                      f"{sorted(set(expected) - set(ids))[:3]}, unknown "
                      f"{sorted(set(ids) - set(expected))[:3]}, repeated "
                      f"{sorted(q for q, n in ids.items() if n > 1)[:3]}")
    if set(sample_ids) != set(expected) or len(sample_ids) != len(expected):
        errors.append("the sample upload names other questions than the four question files")
    for qid, top in rows:
        s = qid.split("_q_")[0]
        if s not in candidates:
            errors.append(f"{qid}: no set")
            continue
        if any(not p for p in top) or len(set(top)) != len(top):
            errors.append(f"{qid}: empty or repeated players in top-5")
        wrong = [p for p in top if not p.startswith(s + "_p_") or p not in candidates[s]]
        if wrong:
            errors.append(f"{qid}: {wrong[:2]} are not candidates of {s}")
    return errors


def combine(test_dir: Path, original: Path, added: Path, out: Path) -> dict[str, object]:
    if out.exists():
        raise SystemExit(f"{out} exists: every produced file gets a new version")
    questions = {s: read_questions(set_files(test_dir, s)[0]) for s in SETS}
    candidates = {s: {g.player_id for g in read_candidates(set_files(test_dir, s)[1])}
                  for s in SETS}
    with open(test_dir / SAMPLE, newline="", encoding="utf-8-sig") as f:
        sample_ids = [r["question_id"] for r in csv.DictReader(f)]
    old = read_player_submission(original)
    new = [(official(q), tuple(official(p) for p in top))
           for q, top in read_player_submission(added)]
    for name, rows, sets in (("original", old, ("pub", "priv")),
                             ("added", new, ("pub2", "priv2"))):
        want = sorted(q.question_id for s in sets for q in questions[s])
        if sorted(q for q, _ in rows) != want:
            raise SystemExit(f"the {name} file does not answer exactly the {sets} questions")
    preds = dict(old) | dict(new)
    order = [q.question_id for s in SETS for q in questions[s]]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".{out.name}.partial"
    try:
        write_player_submission(tmp, preds, order)
        errors = validate(tmp, questions, candidates, sample_ids)
        if errors:
            raise SystemExit(f"{out} failed validation: {errors[:5]}")
        written = dict(read_player_submission(tmp))
        if any(written[q] != top for q, top in old):
            raise SystemExit("the original set's rows changed on the way")
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    files = {s: set_files(test_dir, s) for s in SETS}
    manifest = {
        "file": out.name, "sha256": sha256_file(out), "rows": len(order),
        "rows per set": {s: len(questions[s]) for s in SETS},
        "original": {"path": str(original), "sha256": sha256_file(original)},
        "added": {"path": str(added), "sha256": sha256_file(added)},
        "inputs": {f"{s} {k}": {"path": str(p), "sha256": sha256_file(p)}
                   for s, (q, c) in files.items() for k, p in (("questions", q),
                                                                ("candidates", c))},
        "sample": sha256_file(test_dir / SAMPLE),
        "original rows unchanged": True,
    }
    write_json(out.parent / "manifest.json", manifest)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("relabel")
    r.add_argument("--test-dir", required=True, help="the unzipped v2 folder")
    r.add_argument("--out", required=True)
    c = sub.add_parser("combine")
    c.add_argument("--test-dir", required=True, help="the unzipped v2 folder")
    c.add_argument("--original", required=True, help="an upload of the original 800 questions")
    c.add_argument("--added", required=True, help="submit.make's file for the relabeled set")
    c.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "relabel":
        print(relabel(Path(args.test_dir), Path(args.out)))
    else:
        m = combine(Path(args.test_dir), Path(args.original), Path(args.added), Path(args.out))
        print(f"wrote {args.out} ({m['rows']} rows, sha256 {m['sha256'][:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
