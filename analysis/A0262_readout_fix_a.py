"""Readout fix A: a colour-balance correction and a game-type term on the fused member matrix.

In the upload build, fix A comes after the weighted member fusion and before s-norm (``apply_fix``).
  variant    ``official_check variant`` with fix A (its arguments after ``--``); each label also
             gets ``a0262_fix.json`` with the per-pool slope and prior
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

FIX = {"s_coef": 1.0, "dm_coef": 1.0, "prior_strength": 3.0}
ORDER = ("F = sum_m w_m zscore_rows(M_m) (no s-norm); F' = F - s_coef * b * C + dm_coef * DM3 "
         "(b fitted on F, one slope per pool and split); snorm_scores(F', k); ranks (lower index "
         "first on ties); exp(1 - rank) for ranks 1-5")


def say(*a) -> None:
    import time

    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---- the fix (one implementation for the logo matrices and variant) -----------------------------
# A game is (white: bool, hd: int): the colour the player had in it and its handicap field.

def summaries(groups: list[list[tuple[bool, int]]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per group: number of games, games as White, (HD0, HD1 as Black, HD1 as White) counts
    (HD >= 2 in none of the three)."""
    n = np.array([len(g) for g in groups], dtype=np.int64)
    white = np.array([sum(bool(w) for w, _ in g) for g in groups], dtype=np.int64)
    types = np.zeros((len(groups), 3), dtype=np.int64)
    for i, g in enumerate(groups):
        for w, h in g:
            if h < 2:
                types[i, 0 if h == 0 else 1 + int(bool(w))] += 1
    return n, white, types


def colour_centred(queries, refs) -> np.ndarray:
    """(questions, candidates): the expected number of the candidate's references in the
    question's colours, centred within each question."""
    qn, qw, _ = summaries(queries)
    rn, rw, _ = summaries(refs)
    if (qn == 0).any():
        raise ValueError("a question without games")
    black = rn - rw
    wf = (qw / qn)[:, None]
    same = black * (1 - wf) + (rn - black) * wf
    return same - same.mean(axis=1, keepdims=True)


def type_loglik(queries, refs, strength: float = 3.0) -> tuple[np.ndarray, dict]:
    """DM3: z-scored Dirichlet-multinomial log likelihood of the question's three-category counts
    (HD0, HD1 as Black, HD1 as White) under each candidate's reference counts + the pool prior
    (strength x the pool's shares). A category no reference game has is dropped on both sides."""
    from scipy.special import gammaln

    from aicup_go.player.fusion import zscore_rows

    counts = summaries(refs)[2]
    q = summaries(queries)[2]
    total_refs = counts.sum()
    if total_refs == 0:
        return np.zeros((len(queries), len(refs))), {"prior": [0.0, 0.0, 0.0], "dropped": [0, 1, 2]}
    prior = strength * counts.sum(axis=0) / total_refs
    keep = prior > 0
    a = counts[:, keep] + prior[keep]
    qk = q[:, keep]
    tot = a.sum(axis=1)
    logp = (gammaln(tot)[None, :] - gammaln(tot[None, :] + qk.sum(axis=1)[:, None])
            + (gammaln(qk[:, None, :] + a) - gammaln(a)).sum(axis=-1))
    info = {"prior": [round(float(x), 6) for x in prior],
            "dropped": [int(i) for i in np.flatnonzero(~keep)],
            "reference shares": [round(float(x), 6) for x in counts.sum(axis=0) / total_refs],
            "query shares": [round(float(x), 6) for x in q.sum(axis=0) / max(q.sum(), 1)]}
    return zscore_rows(logp), info


def apply_fix(fused: np.ndarray, centred: np.ndarray, dm: np.ndarray, s_coef: float,
              dm_coef: float) -> tuple[np.ndarray, float]:
    """F' = F - s_coef * b * C + dm_coef * DM, on the fused matrix F (weighted sum of z-scored
    members, before s-norm). C = ``colour_centred``; b = sum(F * C) / sum(C * C), one slope per
    pool fitted on F; DM = ``type_loglik``. Coefficients 0 return F itself (the same object: bit
    for bit)."""
    out, slope = fused, 0.0
    if s_coef:
        denom = (centred ** 2).sum()
        slope = float((fused * centred).sum() / denom) if denom else 0.0
        out = out - (s_coef * slope) * centred
    if dm_coef:
        out = out + dm_coef * dm
    return out, slope


def fix_terms(queries, refs, strength: float = FIX["prior_strength"]):
    centred = colour_centred(queries, refs)
    dm, info = type_loglik(queries, refs, strength)
    return centred, dm, info


def scored(mat: np.ndarray, t: np.ndarray, k: int | None) -> tuple[np.ndarray, np.ndarray]:
    from A0259_official_check import ranks_of, task_score

    from aicup_go.player.assign import snorm_scores

    s = snorm_scores(mat, k) if k else mat
    return s, task_score(ranks_of(s, t))


# ---- logo ---------------------------------------------------------------------------------------

def raw_games(test_dir: Path, pool: str) -> dict[str, tuple[bool, int]]:
    """Official game id -> (white, HD) from the raw candidates2 file (``HD[n]`` kept)."""
    from aicup_go.player.hd_member import hd_of
    from aicup_go.submit.formats import read_candidates
    from aicup_go.submit.v2 import set_files

    f = set_files(test_dir, pool + "2")[1]
    return {g.game_id: (g.color == "W", hd_of(g.sgf)) for g in read_candidates(f)}


def logo_inputs(meta: dict, pool: str, test_dir: Path | None) -> tuple[np.ndarray, np.ndarray, dict]:
    """(600, 10) colour (True = White) and HD of every candidate game, game id order."""
    have = f"white_{pool}" in meta and f"hd_{pool}" in meta
    raw = raw_games(test_dir, pool) if test_dir and test_dir.exists() else None
    ids = meta[f"games_{pool}"]
    note: dict = {"from": "meta.npz (official_check logo: canon.json)" if have else None}
    if raw is not None:
        rw = np.array([[raw[str(g)][0] for g in row] for row in ids])
        rh = np.array([[raw[str(g)][1] for g in row] for row in ids], dtype=np.int64)
    if have:
        white = np.asarray(meta[f"white_{pool}"], dtype=bool)
        hd = np.asarray(meta[f"hd_{pool}"], dtype=np.int64)
        if raw is not None:
            bad_w, bad_h = int((white != rw).sum()), int((hd != rh).sum())
            note["checked against"] = str(test_dir)
            note["colour mismatches"], note["HD mismatches"] = bad_w, bad_h
            if bad_w or bad_h:
                raise SystemExit(f"{pool}: meta colours/HD differ from {test_dir} "
                                 f"({bad_w} colours, {bad_h} HD)")
        else:
            note["checked against"] = None
    else:
        if raw is None:
            raise SystemExit(f"meta.npz has no white_{pool}/hd_{pool} and no --test-dir with the "
                             "raw candidates2 files to rebuild them from")
        white, hd = rw, rh
        note["from"] = f"{test_dir} (raw candidates2, by official game id)"
    note["HD values"] = {str(v): int(c) for v, c in zip(*np.unique(hd, return_counts=True))}
    note["White share"] = round(float(white.mean()), 5)
    return white, hd, note


def logo_groups(white: np.ndarray, hd: np.ndarray, q: np.ndarray):
    """As ``official_check.episode``: candidate i's question = their games at q[i]; their
    references = the other 10 - k games (every candidate gives one question)."""
    n = white.shape[0]
    mask = np.ones(white.shape, dtype=bool)
    mask[np.arange(n)[:, None], q] = False
    queries = [[(bool(white[i, j]), int(hd[i, j])) for j in q[i]] for i in range(n)]
    refs = [[(bool(white[i, j]), int(hd[i, j])) for j in np.flatnonzero(mask[i])] for i in range(n)]
    return queries, refs


# ---- variant: official_check variant with fix A after the fusion -----------------------------------

def upload_pool_fix(pool: str, cands, qids, s: np.ndarray, inp, look, s_coef: float,
                    dm_coef: float, rec: list) -> np.ndarray:
    qs = inp.questions[pool]
    if [q.question_id for q in qs] != list(qids):
        raise SystemExit(f"{pool}: questions out of order")
    by: dict = defaultdict(list)
    for g in inp.candidates[pool]:
        by[g.player_id].append((g.color == "W", look(g.sgf)))
    if sorted(by) != sorted(cands) or any(len(by[c]) == 0 for c in cands):
        raise SystemExit(f"{pool}: candidates out of order")
    refs = [by[c] for c in cands]
    queries = [[(col == "W", look(sgf)) for sgf, col in zip(q.sgfs, q.colors, strict=True)] for q in qs]
    centred, dm, info = fix_terms(queries, refs)
    out, slope = apply_fix(np.asarray(s, dtype=np.float64), centred, dm, s_coef, dm_coef)
    hd = [h for g in refs for _, h in g] + [h for g in queries for _, h in g]
    rec.append({"pool": pool, "slope": slope, "DM3": info, "s_coef": s_coef, "dm_coef": dm_coef,
                "HD values (questions + references)": {str(v): int(c) for v, c in
                                                       zip(*np.unique(hd, return_counts=True))},
                "fused sha256": hashlib.sha256(np.ascontiguousarray(s, dtype=np.float64)).hexdigest(),
                "changed": out is not s})
    return out


def run_variant(rest: list[str], s_coef: float, dm_coef: float, suffix: str | None,
                expect_identical: bool) -> int:
    import A0259_official_check as A

    import aicup_go.player.fusion as fmod
    from aicup_go.player.hd_member import canon_lookup

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--run", default=A.RUN)
    pre.add_argument("--out", required=True)
    pre.add_argument("--config", action="append", required=True)
    known, others = pre.parse_known_args(rest)
    if expect_identical and not any(x == "--compare" or x.startswith("--compare=") for x in others):
        raise SystemExit("--expect-identical needs official_check's --compare (the config's own upload)")
    run = Path(known.run).absolute()  # official_check's main makes it absolute the same way
    out = Path(known.out).absolute()
    look = canon_lookup(str(run / "canon/player/canon.json"))
    if suffix is None:
        suffix = "-fixA" if (s_coef, dm_coef) == (FIX["s_coef"], FIX["dm_coef"]) else \
            f"-fixA-s{s_coef:g}-d{dm_coef:g}"
    cfgdir = out / "a0262_configs"
    cfgdir.mkdir(parents=True, exist_ok=True)
    orig = fmod.ScoreFusion
    rc = 0
    for c in [Path(x).absolute() for x in known.config]:  # official_check's main changes the directory
        cfg = json.loads(c.read_text(encoding="utf-8"))
        label = str(cfg.get("label", "")) + suffix
        f = cfgdir / f"{label}.json"
        if f.exists() or (out / label).exists():
            raise SystemExit(f"{f} or {out / label} exists: every variant gets a new label")
        cfg2 = {**cfg, "label": label,
                "note": f"fix A after the fusion of {c.name}: S coefficient {s_coef:g}, "
                        f"DM3 coefficient {dm_coef:g}, prior strength {FIX['prior_strength']:g}"}
        f.write_text(json.dumps(cfg2, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        rec: list = []

        class FixedFusion(orig):  # the upload's fusion, then fix A on each pool's fused matrix
            def predict(self, inp, _rec=rec):
                res = orig.predict(self, inp)
                return {p: (cs, qs, upload_pool_fix(p, cs, qs, s, inp, look, s_coef, dm_coef, _rec))
                        for p, (cs, qs, s) in res.items()}

        fmod.ScoreFusion = FixedFusion
        try:
            r = A.main(["variant", *others, "--run", str(run), "--out", str(out), "--config", str(f)])
        finally:
            fmod.ScoreFusion = orig
        if r:
            return r
        by_pool: dict = {}
        for x in rec:  # the fusion is predicted twice per pool (assign path, saved arrays)
            prev = by_pool.setdefault(x["pool"], x)
            if prev["fused sha256"] != x["fused sha256"] or prev["slope"] != x["slope"]:
                raise SystemExit(f"{label} {x['pool']}: two fusions of one pool differ")
        rep = json.loads((out / label / "variant.json").read_text(encoding="utf-8"))
        fix_rep = {"config": str(c), "label": label, "fix": {**FIX, "order": ORDER},
                   "s_coef": s_coef, "dm_coef": dm_coef, "pools": by_pool,
                   "file": rep["file"], "sha256": rep["sha256"],
                   "byte-identical to the compare file": rep["byte-identical to the compare file"],
                   "vs compare file": {p: rep["pools"][p].get("vs compare file") for p in rep["pools"]}}
        (out / label / "a0262_fix.json").write_text(json.dumps(fix_rep, indent=1, ensure_ascii=False)
                                                   + "\n", encoding="utf-8")
        say(f"{label}: slopes " + ", ".join(f"{p} {v['slope']:+.6f}" for p, v in by_pool.items())
            + f"; sha256 {rep['sha256'][:12]}; byte-identical to compare "
              f"{rep['byte-identical to the compare file']}")
        if expect_identical and rep["byte-identical to the compare file"] is not True:
            say(f"FAIL {label}: expected byte-identical to the compare file")
            rc = 1
    return rc


def cmd_variant(a, rest) -> int:
    if a.expect_identical and (a.s_coef or a.dm_coef):
        raise SystemExit("--expect-identical is for --s-coef 0 --dm-coef 0")
    return run_variant(rest, a.s_coef, a.dm_coef, a.suffix, a.expect_identical)


def main(argv=None) -> int:
    from aicup_go.common.repro import require_hash_seed

    argv = list(sys.argv[1:] if argv is None else argv)
    rest: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    va = sub.add_parser("variant", help="official_check variant + fix A; its arguments after --")
    va.add_argument("--s-coef", type=float, default=FIX["s_coef"])
    va.add_argument("--dm-coef", type=float, default=FIX["dm_coef"])
    va.add_argument("--suffix", help="label suffix (default -fixA, or -fixA-s<s>-d<d>)")
    va.add_argument("--expect-identical", action="store_true",
                    help="with coefficients 0: fail unless the file equals --compare byte for byte")
    a = ap.parse_args(argv)
    require_hash_seed()
    if not rest:
        raise SystemExit("variant: official_check variant's arguments go after --")
    return cmd_variant(a, rest)


if __name__ == "__main__":
    raise SystemExit(main())
