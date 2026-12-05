"""The local-shape counting method on small synthetic pools."""

from __future__ import annotations

import random

import numpy as np
import pytest

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.common.symmetry import TABLES
from aicup_go.player.shapes import LocalShapePlayer, burst_weights
from aicup_go.submit.formats import CandidateGame, Question


def sgf_of(points: list[int]) -> str:
    moves = "".join(f";{'BW'[i % 2]}[{chr(97 + p % 19)}{chr(97 + p // 19)}]"
                    for i, p in enumerate(points))
    return f"(;SZ[19]{moves})"


def pool(seed: int = 0, n_cand: int = 6, refs: int = 4, turn: int = 0):
    """Candidates with random reference games; question i repeats one reference game of
    candidate i (so its shapes are that candidate's)."""
    rng = random.Random(seed)
    games = {c: [rng.sample(range(361), 80) for _ in range(refs)] for c in range(n_cand)}
    if turn:
        games = {c: [[int(TABLES[turn][p]) for p in g] for g in gs] for c, gs in games.items()}
    cands = [CandidateGame(f"pub_g_{c * refs + j:06d}", f"pub_p_{c:04d}", sgf_of(g), "B")
             for c, gs in games.items() for j, g in enumerate(gs)]
    qs = [Question(f"pub_q_{c:04d}", (sgf_of(games[c][0]),), ("B",)) for c in range(n_cand)]
    return EpisodeInput({"pub": qs}, {"pub": cands})


def test_a_copied_reference_game_points_to_its_owner():
    for combine in ("sum", "backoff"):
        cands, qids, s = LocalShapePlayer(combine=combine, backoff_m=2).predict(pool())["pub"]
        assert s.shape == (len(qids), len(cands))
        assert np.array_equal(s.argmax(axis=1), np.arange(len(qids)))


def test_turning_every_board_changes_nothing():
    m = LocalShapePlayer(sizes=(3, 5, 7))
    a = m.predict(pool())["pub"][2]
    b = LocalShapePlayer(sizes=(3, 5, 7)).predict(pool(turn=5))["pub"][2]
    assert np.allclose(a, b)


def test_shuffled_references_lose_the_link():
    s = LocalShapePlayer(shuffle_refs=True).predict(pool())["pub"][2]
    assert not np.array_equal(s.argmax(axis=1), np.arange(s.shape[0]))


def brute(tokens_ref: dict[int, list[int]], query: list[int], a: float, oov: str) -> np.ndarray:
    cands = sorted(tokens_ref)
    pool_count: dict[int, int] = {}
    for c in cands:
        for t in tokens_ref[c]:
            pool_count[t] = pool_count.get(t, 0) + 1
    total = sum(pool_count.values())
    out = np.zeros(len(cands))
    for i, c in enumerate(cands):
        n_c = len(tokens_ref[c])
        for t in query:
            if t in pool_count:
                p = pool_count[t] / total
                out[i] += np.log((tokens_ref[c].count(t) + a * p) / (n_c + a)) - np.log(p)
            elif oov == "keep":
                out[i] += np.log(a) - np.log(n_c + a)
    return out


@pytest.mark.parametrize("oov", ["drop", "keep"])
def test_terms_match_a_direct_count(oov):
    rng = np.random.default_rng(0)
    refs = {c: rng.integers(0, 12, size=rng.integers(5, 15)).tolist() for c in range(4)}
    query = rng.integers(0, 15, size=20).tolist()  # 12-14 never seen
    m = LocalShapePlayer(sizes=(3,), a=3.0, oov=oov)
    owner = np.concatenate([[c] * len(refs[c]) for c in sorted(refs)])
    model = m._model(np.concatenate([refs[c] for c in sorted(refs)]).astype(np.int64), owner, 4)
    got = m._terms(model, np.array(query, dtype=np.int64), 3.0, 4)[0].sum(axis=1)
    assert np.allclose(got, brute(refs, query, 3.0, oov))


def test_sum_and_backoff_reduce_to_one_size():
    inp = pool(seed=3)
    one = LocalShapePlayer(sizes=(5,), a=7.0).predict(inp)["pub"][2]
    summed = LocalShapePlayer(sizes=(3, 5), a=[7.0, 7.0], weights=[0.0, 1.0]).predict(inp)["pub"][2]
    assert np.allclose(one, summed)
    # backoff never moves up when no larger shape is common enough
    small = LocalShapePlayer(sizes=(3,), a=7.0).predict(inp)["pub"][2]
    never = LocalShapePlayer(sizes=(3, 5), a=7.0, combine="backoff",
                             backoff_m=10**9).predict(inp)["pub"][2]
    assert np.allclose(small, never)


def test_settings_are_checked():
    for bad in ({"sizes": (4,)}, {"combine": "max"}, {"oov": "skip"}, {"a": [1.0]},
                {"a": -1.0}, {"weights": [1.0]}):
        with pytest.raises(ValueError):
            LocalShapePlayer(**bad)


def test_burst_weights_count_repeats_as_a_power():
    t = np.array([7, 3, 7, 7, 3, 9])
    w = burst_weights(t, 0.5)
    assert np.allclose([w[t == v].sum() for v in (7, 3, 9)], [3 ** 0.5, 2 ** 0.5, 1.0])
    assert np.array_equal(burst_weights(t, 1.0), np.ones(6))
    assert burst_weights(np.array([], dtype=np.int64), 0.5).shape == (0,)


def test_burst_one_is_the_plain_sum_and_lower_values_change_scores():
    for combine in ("sum", "backoff"):
        a = LocalShapePlayer(combine=combine, backoff_m=2).predict(pool())["pub"][2]
        b = LocalShapePlayer(combine=combine, backoff_m=2, burst=1.0).predict(pool())["pub"][2]
        c = LocalShapePlayer(combine=combine, backoff_m=2, burst=0.5).predict(pool())["pub"][2]
        assert np.array_equal(a, b)
        assert not np.allclose(a, c)
        assert np.array_equal(c.argmax(axis=1), np.arange(len(c)))
    with pytest.raises(ValueError):
        LocalShapePlayer(burst=0.0)
