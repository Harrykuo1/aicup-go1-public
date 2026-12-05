"""Opponent insurance for the level network scored on both sides (``rank.levelnet2``).

Per pool: ``excess`` (the mean gap between the opponent- and own-based expected levels, against
the reference gap), ``spread`` (the gaps' standard deviation) and ``agreement`` (their
correlation). Above its threshold, ``excess`` shifts the opponent sums back and ``spread`` falls
back to w = 1; agreement below 0.6 drops the opponents. References and thresholds (99.5th
percentiles over clean pools) come from the network's held-out training players.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from aicup_go.common.repro import derive_seed
from aicup_go.rank.levelnet import SIZES, T_GRID

POOL = 400
CLEAN_POOLS = 2000
QUANTILE = 0.995
MIN_AGREEMENT = 0.6
MIN_QUESTIONS = 30  # held-out questions needed to fit a size's temperatures
SEED = 20261003


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def expected_level(z: np.ndarray) -> np.ndarray:
    return softmax(z) @ np.arange(z.shape[-1])


def best_temperature(s: np.ndarray, y: np.ndarray) -> float:
    """The temperature of ``softmax(s / T)`` with the lowest log loss of levels ``y`` (the
    networks' grid, ``levelnet.T_GRID``)."""
    best = (np.inf, 1.0)
    for t in map(float, T_GRID):
        z = s / t
        z = z - z.max(axis=1, keepdims=True)
        nll = float(-(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(axis=1))).mean())
        if nll < best[0]:
            best = (nll, t)
    return best[1]


def shift_levels(v: np.ndarray, d: float) -> np.ndarray:
    """Every row of per-level sums moved by ``d`` levels (positive: towards stronger)."""
    x = np.arange(v.shape[1])
    return np.vstack([np.interp(x - d, x, row) for row in v])


def held_out_questions(held: dict[str, np.ndarray], seed: int = SEED) -> dict[str, np.ndarray]:
    """Exam-shaped questions of the held-out games: per size k, disjoint groups of k games of
    one player in one colour. Returns the summed ``own``/``opp`` sums, ``size``, ``colour``,
    ``level``."""
    by: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, (p, c) in enumerate(zip(held["player"], held["colour"])):
        by[(str(p), str(c))].append(i)
    rows = defaultdict(list)
    for k in SIZES:
        for (p, c), idx in sorted(by.items()):
            order = np.random.default_rng(derive_seed(seed, "insurance", k, p, c)).permutation(
                len(idx))
            for j in range(len(idx) // k):
                g = [idx[order[j * k + i]] for i in range(k)]
                rows["own"].append(held["own"][g].sum(axis=0))
                rows["opp"].append(held["opp"][g].sum(axis=0))
                rows["size"].append(k)
                rows["colour"].append(c)
                rows["level"].append(int(held["level"][g[0]]))
    return {k: np.array(v) for k, v in rows.items()}


def per_size(values: dict[int, float], sizes: np.ndarray) -> np.ndarray:
    ks = sorted(values)
    return np.interp(sizes, ks, [values[k] for k in ks])


def pool_statistics(own: np.ndarray, opp: np.ndarray, sizes: np.ndarray,
                    colours: Sequence[str], ref: dict) -> dict[str, float]:
    t = per_size({int(k): v for k, v in ref["t_ref"].items()}, sizes)[:, None]
    a, b = expected_level(own / t), expected_level(opp / t)
    gap = b - a
    excess = float(np.mean(gap - np.array([ref["gap_ref"][c] for c in colours])))
    spread = float(np.std(gap, ddof=1)) if len(gap) > 1 else 0.0
    agree = float(np.corrcoef(a, b)[0, 1]) if len(gap) > 2 and a.std() > 0 and b.std() > 0 \
        else 1.0
    return {"excess": excess, "spread": spread, "agreement": agree}


def calibrate(held: dict[str, np.ndarray], seed: int = SEED) -> dict:
    """References and thresholds from a network's held-out games (the levels only fit the
    temperatures and weight the levels equally)."""
    q = held_out_questions(held, seed)
    n_levels = q["own"].shape[1]
    t_ref, t_own = {}, {}
    for k in SIZES:  # sizes without held-out questions take their neighbours' temperatures
        m = q["size"] == k
        if m.sum() >= MIN_QUESTIONS:
            t_ref[k] = best_temperature(q["own"][m] + q["opp"][m], q["level"][m])
            t_own[k] = best_temperature(q["own"][m], q["level"][m])
    if not t_ref:
        raise ValueError("no question size has enough held-out questions")
    ref = {"t_ref": t_ref, "t_own": t_own}
    t = per_size(t_ref, q["size"])[:, None]
    a, b = expected_level(q["own"] / t), expected_level(q["opp"] / t)
    gap = b - a
    levels = [lv for lv in range(n_levels) if np.any(q["level"] == lv)]
    ref["gap_ref"] = {c: float(np.mean([gap[(q["colour"] == c) & (q["level"] == lv)].mean()
                                        for lv in levels
                                        if np.any((q["colour"] == c) & (q["level"] == lv))]))
                      for c in ("B", "W")}
    # clean pools: level-balanced draws of POOL questions
    rng = np.random.default_rng(derive_seed(seed, "insurance-clean"))
    by_level = {lv: np.flatnonzero(q["level"] == lv) for lv in levels}
    per = POOL // len(levels)
    stats = []
    for _ in range(CLEAN_POOLS):
        idx = np.concatenate([rng.choice(by_level[lv], per) for lv in levels])
        stats.append(pool_statistics(q["own"][idx], q["opp"][idx], q["size"][idx],
                                     q["colour"][idx], ref))
    ex = np.array([abs(s["excess"]) for s in stats])
    sp = np.array([s["spread"] for s in stats])
    ag = np.array([s["agreement"] for s in stats])
    ref.update({"tau_excess": float(np.quantile(ex, QUANTILE)),
                "tau_spread": float(np.quantile(sp, QUANTILE)),
                "min_agreement": MIN_AGREEMENT,
                "clean_agreement_median": float(np.median(ag)),
                "clean_agreement_0.5pct": float(np.quantile(ag, 1 - QUANTILE)),
                "questions": len(q["size"]), "pool": POOL, "clean_pools": CLEAN_POOLS,
                "seed": seed})
    return ref


def load_held(path: str | Path) -> dict[str, np.ndarray]:
    z = np.load(path)
    return {k: z[k] for k in ("player", "colour", "level", "own", "opp")}


def decide(stats: dict[str, float], ref: dict) -> dict[str, bool]:
    return {"shift": abs(stats["excess"]) > ref["tau_excess"],
            "down": stats["spread"] > ref["tau_spread"],
            "drop": stats["agreement"] < ref["min_agreement"]}


def insured_logits(own: np.ndarray, opp: np.ndarray, sizes: np.ndarray, colours: Sequence[str],
                   weights: Sequence[tuple[float, float]], ref: dict) -> tuple[np.ndarray, dict]:
    """Per-question logits of one pool with the rules applied. ``weights``: each question's
    fitted (w, T). Returns the logits and the pool's statistics and decisions."""
    stats = pool_statistics(own, opp, sizes, colours, ref)
    rules = decide(stats, ref)
    if rules["shift"]:
        opp = shift_levels(opp, -stats["excess"])
    if rules["drop"]:
        t = per_size({int(k): v for k, v in ref["t_own"].items()}, sizes)[:, None]
        z = own / t
    elif rules["down"]:
        t = per_size({int(k): v for k, v in ref["t_ref"].items()}, sizes)[:, None]
        z = (own + opp) / t
    else:
        w = np.array([x[0] for x in weights])[:, None]
        t = np.array([x[1] for x in weights])[:, None]
        z = (own + w * opp) / t
    return z, {**{k: round(v, 4) for k, v in stats.items()}, **rules}
