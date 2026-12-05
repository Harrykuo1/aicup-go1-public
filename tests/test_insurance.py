"""The opponent insurance in the upload path, on synthetic per-game sums."""

from __future__ import annotations

import numpy as np

from aicup_go.rank.insurance import (
    calibrate,
    decide,
    insured_logits,
    pool_statistics,
    shift_levels,
)

LEVELS = np.arange(10)


def games(rng, n_players=30, n_games=25, opp_shift=0.0, opp_random=False, prefix="p"):
    """Per-game sums: own and opponent log-likelihoods peaked at the player's level (the
    opponent's around it, with white's opponents a little weaker), plus noise."""
    rows = {"player": [], "colour": [], "level": [], "own": [], "opp": []}
    for lv in LEVELS:
        for i in range(n_players):
            for c in ("B", "W"):
                for _ in range(n_games):
                    lo = lv + rng.normal(0, 0.7) + (-0.3 if c == "W" else 0.0) + opp_shift
                    if opp_random:
                        lo = rng.uniform(0, 9)
                    rows["player"].append(f"{prefix}{lv}-{i}")
                    rows["colour"].append(c)
                    rows["level"].append(lv)
                    rows["own"].append(-0.5 * (LEVELS - lv) ** 2 + rng.normal(0, 1.0, 10))
                    rows["opp"].append(-0.5 * (LEVELS - lo) ** 2 + rng.normal(0, 1.0, 10))
    return {k: np.array(v) for k, v in rows.items()}


def pool(held, rng, k=10, n=400):
    """``n`` questions of ``k`` games of one player and colour, levels balanced."""
    own, opp, colour = [], [], []
    keys = sorted({(p, c) for p, c in zip(held["player"], held["colour"])})
    for j in rng.choice(len(keys), n, replace=False):
        p, c = keys[j]
        idx = np.flatnonzero((held["player"] == p) & (held["colour"] == c))[:k]
        own.append(held["own"][idx].sum(0))
        opp.append(held["opp"][idx].sum(0))
        colour.append(c)
    return np.array(own), np.array(opp), np.full(n, k), colour


def test_references_and_clean_pools():
    rng = np.random.default_rng(0)
    ref = calibrate(games(rng))
    assert ref["gap_ref"]["W"] < ref["gap_ref"]["B"]  # white's opponents are weaker here
    assert ref["tau_excess"] > 0 and ref["tau_spread"] > 0
    assert ref["clean_agreement_median"] > 0.8
    fresh = games(np.random.default_rng(1), prefix="q")
    fired = [any(decide(pool_statistics(*pool(fresh, np.random.default_rng(s)), ref),
                        ref).values()) for s in range(10)]
    assert sum(fired) <= 1


def test_rules_fire_on_stressed_pools():
    ref = calibrate(games(np.random.default_rng(0)))
    up = games(np.random.default_rng(2), opp_shift=2.0, prefix="u")
    own, opp, sizes, colour = pool(up, np.random.default_rng(3))
    stats = pool_statistics(own, opp, sizes, colour, ref)
    assert decide(stats, ref)["shift"] and stats["excess"] > 1.0
    back = pool_statistics(own, shift_levels(opp, -stats["excess"]), sizes, colour, ref)
    assert abs(back["excess"]) < abs(stats["excess"]) / 3
    rnd = games(np.random.default_rng(4), opp_random=True, prefix="r")
    stats = pool_statistics(*pool(rnd, np.random.default_rng(5)), ref)
    assert decide(stats, ref)["drop"]


def test_no_rule_keeps_the_fitted_weights():
    ref = calibrate(games(np.random.default_rng(0)))
    fresh = games(np.random.default_rng(6), prefix="f")
    own, opp, sizes, colour = pool(fresh, np.random.default_rng(7))
    z, info = insured_logits(own, opp, sizes, colour, [(2.0, 7.0)] * len(own), ref)
    if not (info["shift"] or info["down"] or info["drop"]):
        np.testing.assert_allclose(z, (own + 2.0 * opp) / 7.0)
    z, info = insured_logits(own, opp, sizes, colour, [(2.0, 7.0)] * len(own),
                             {**ref, "min_agreement": 2.0})  # force the drop rule
    assert info["drop"]
    t = np.interp(10, sorted(ref["t_own"]), [ref["t_own"][k] for k in sorted(ref["t_own"])])
    np.testing.assert_allclose(z, own / t)


def test_shift_levels_moves_the_peak():
    v = -0.5 * (LEVELS[None, :] - 3.0) ** 2
    assert int(np.argmax(shift_levels(v, 2.0)[0])) == 5
