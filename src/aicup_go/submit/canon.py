"""Take ``HD[n]`` out of the official test files before any member reads them.

Some members choose games by a hash of the record's text, so this writes copies of the test files
with only the root ``HD[<digits>]`` removed (values kept in ``canon.json``, keyed by the copy's
record text); ``--to-training`` also rewrites the records in the training format.

    PYTHONHASHSEED=0 uv run --locked python -m aicup_go.submit.canon --out <dir> <files> ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from aicup_go.common.moves import game_points
from aicup_go.common.repro import require_hash_seed
from aicup_go.common.runs import check_clean, sha256_file, write_json
from aicup_go.common.sgf import SGFError, parse_sgf
from aicup_go.submit.formats import CandidateGame, Question, write_candidates, write_questions
from aicup_go.submit.turnback import _check_readings, read_items

HD_PROP = re.compile(r"(?<![A-Z])HD\[([^\]]*)\]")


def root_end(sgf: str) -> int:
    """Index just past the root node: the next ``;``, ``(`` or ``)`` outside a property value."""
    j, inside = sgf.index(";") + 1, False
    while j < len(sgf):
        ch = sgf[j]
        if inside:
            if ch == "\\":
                j += 2
                continue
            inside = ch != "]"
        elif ch == "[":
            inside = True
        elif ch in ";()":
            return j
        j += 1
    return len(sgf)


def strip_hd(sgf: str) -> tuple[str, int | None]:
    """The record without its root ``HD[n]``, and ``n`` (``None`` when there was none)."""
    found = list(HD_PROP.finditer(sgf))
    if not found:
        return sgf, None
    end = root_end(sgf)
    if len(found) > 1 or found[0].start() >= end:
        raise ValueError(f"HD must appear once, in the root node: {sgf[:80]!r}")
    m = found[0]
    if not m.group(1).isdigit():
        raise ValueError(f"HD value {m.group(1)!r} is not a whole number")
    return sgf[:m.start()] + sgf[m.end():], int(m.group(1))


# handicap stone points for HD 2-9 (SGF coordinates)
POINTS = {2: "pd dp", 3: "pd dp dd", 4: "pd dp dd pp", 5: "pd dp dd pp jj", 6: "pd dp dd pp dj pj",
          7: "pd dp dd pp dj pj jj", 8: "pd dp dd pp dj pj jd jp", 9: "pd dp dd pp dj pj jd jp jj"}


def _xy(point: int | None) -> str:
    if point is None:
        return ""
    y, x = divmod(point, 19)
    return chr(97 + x) + chr(97 + y)


def to_training(sgf: str) -> tuple[str, dict[str, object]]:
    """The record in the training convention, and what was changed. The record is written again
    from its moves as ``(;SZ[19];B[..];W[..]...)``: ``AB`` handicap stones must be exactly the
    standard points for the record's HD (or ``HA``) and are dropped; a handicap record (HD >= 2)
    whose first move is labelled W gets its labels swapped back (the upper hand's moves carry B);
    other root properties are dropped and counted. The moves' points never change; anything else
    (AW / AE, stones off those points, a W first move without handicap, another board size) is
    refused."""
    try:
        g = parse_sgf(sgf)
    except SGFError as exc:
        raise ValueError(f"the parser refuses it: {exc}") from exc
    if g.size != 19:
        raise ValueError(f"board size {g.size}")
    n = None
    for prop in ("HD", "HA"):
        if prop in g.props:
            v = g.props[prop][0]
            if not v.isdigit() or (n is not None and int(v) != n):
                raise ValueError(f"{prop}[{v}] disagrees with the handicap {n}")
            n = int(v)
    if set(g.setup) - {"AB"}:
        raise ValueError(f"set-up stones {sorted(g.setup)}")
    if "AB" in g.setup:
        want = set(POINTS.get(n or 0, "").split())
        got = {_xy(p) for p in g.setup["AB"]}
        if not want or got != want:
            raise ValueError(f"AB {sorted(got)} are not the handicap points of HD {n}")
    first = g.moves[0][0] if g.moves else "B"
    swap = bool(n and n >= 2 and first == "W")
    if first == "W" and not swap:
        raise ValueError("a W first move without handicap stones")
    moves = [(("W" if c == "B" else "B") if swap else c, p) for c, p in g.moves]
    text = "(;SZ[19]" + "".join(f";{c}[{_xy(p)}]" for c, p in moves) + ")"
    dropped = sorted((set(g.props) - {"SZ", "HD"}) | (set(g.setup) & {"AB"}))
    return text, {"hd": n, "swapped": swap, "dropped": dropped}


def game_key(sgf: str) -> str:
    return hashlib.blake2b(sgf.encode(), digest_size=16).hexdigest()


def canon_file(src: Path, dst: Path, hd: dict[str, int], training: bool = False
               ) -> dict[str, object]:
    kind, items, sgfs, pool = read_items(src)
    if not training:  # --to-training reads records the two readers may read apart (AB)
        _check_readings(src.name, sgfs, "before")
    new: dict[str, str] = {}
    values, changes = Counter(), Counter()
    swapped: set[str] = set()
    for s in sgfs:
        try:
            if training:
                c, info = to_training(s)
                n = info["hd"]
                changes.update(info["dropped"])
                if info["swapped"]:
                    swapped.add(s)
                    changes["labels swapped back"] += 1
            else:
                c, n = strip_hd(s)
        except ValueError as exc:
            raise SystemExit(f"{src.name}: {exc}") from exc
        new[s] = c
        values["none" if n is None else str(n)] += 1
        if n is not None:
            k = game_key(c)
            if hd.setdefault(k, n) != n:
                raise SystemExit(f"{src.name}: one record text carries HD {hd[k]} and {n}")
    if kind == "questions":
        out: list = [Question(q.question_id, tuple(new[x] for x in q.sgfs), q.colors)
                     for q in items]
        write_questions(dst, out)
        copied = [s for q in out for s in q.sgfs]
    else:
        out = [CandidateGame(g.game_id, g.player_id, new[g.sgf], g.color) for g in items]
        write_candidates(dst, out)
        copied = [g.sgf for g in out]
    _check_readings(src.name, copied, "after")
    for i, (a, b) in enumerate(zip(sgfs, copied)):
        moves_a = [(c, p) for c, p in parse_sgf(a).moves]
        (cb, pb) = game_points(b)
        flip = a in swapped
        same = (len(moves_a) == len(pb) and all(
            ("BW"[int(cb[j])] == (("W" if c == "B" else "B") if flip else c))
            and (pb[j] == (361 if p is None else p)) for j, (c, p) in enumerate(moves_a)))
        if not same:
            raise SystemExit(f"{src.name}: record {i + 1} changed its moves")
    return {"file": src.name, "kind": kind, "pool": pool, "games": len(sgfs),
            "HD values": dict(sorted(values.items())), "changes": dict(sorted(changes.items())),
            "sha256 before": sha256_file(src), "sha256 after": sha256_file(dst)}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--to-training", action="store_true",
                    help="write every record again in the training convention")
    ap.add_argument("files", nargs="+")
    args = ap.parse_args(argv)
    require_hash_seed()
    state = check_clean(args.allow_dirty)
    out = Path(args.out)
    srcs = [Path(f) for f in args.files]
    if len({p.name for p in srcs}) != len(srcs):
        raise SystemExit("two input files share a name")
    if (out / "canon.json").exists() or any((out / s.name).exists() for s in srcs):
        raise SystemExit(f"{out} already holds canonical files")
    out.mkdir(parents=True, exist_ok=True)
    stage = out / f".staging-{os.getpid()}"
    stage.mkdir()
    hd: dict[str, int] = {}
    try:
        done = [canon_file(src, stage / src.name, hd, args.to_training) for src in srcs]
        for src in srcs:  # every file done: only then move the copies into --out
            os.replace(stage / src.name, out / src.name)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    rec = {"mode": "to-training" if args.to_training else "strip HD", "files": done,
           "records with HD": len(hd), "hd": hd, "git": state}
    write_json(out / "canon.json", rec)
    print(json.dumps({k: v for k, v in rec.items() if k != "hd"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
