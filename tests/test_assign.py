"""assign-player: a pool's first answers decided together (one-to-one), behind the switch."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.player.assign import (
    AssignPlayer,
    assigned_scores,
    snorm_scores,
    switch_statistics,
)


def hungarian_order(s: np.ndarray) -> np.ndarray:
    """The reference order: the assigned candidate first, then the member's order."""
    r, c = linear_sum_assignment(-s)
    order = np.argsort(-s, axis=1, kind="stable")
    out = order.copy()
    for q, cand in zip(r, c):
        out[q] = np.concatenate([[cand], order[q][order[q] != cand]])
    return out


def test_assigned_first_answers_and_kept_order():
    rng = np.random.default_rng(0)
    s = rng.normal(size=(30, 30))
    s[3] = s[4] + 0.01  # two questions that want the same first answer
    got = np.argsort(-assigned_scores(s), axis=1, kind="stable")
    want = hungarian_order(s)
    np.testing.assert_array_equal(got[:, :5], want[:, :5])
    assert len(set(got[:, 0].tolist())) == 30


def test_switch_statistics():
    s = np.eye(5) + 0.01
    assert switch_statistics(s) == {"distinct_first": 1.0, "mutual_best": 1.0}
    s[1] = s[0]  # question 1 copies question 0
    st = switch_statistics(s)
    assert st["distinct_first"] == 0.8 and st["mutual_best"] == 0.8


class Fixed:
    task = "player"

    def __init__(self, s):
        self.s = s

    def params(self):
        return {}

    def predict(self, inp):
        n = self.s.shape[0]
        return {"pub": ([f"c{i}" for i in range(n)], [f"q{i}" for i in range(n)], self.s)}


def test_switch_decides_per_pool():
    rng = np.random.default_rng(1)
    clean = np.eye(50) * 3 + rng.normal(0, 0.3, (50, 50))
    m = AssignPlayer(Fixed(clean), "fixed")
    out = m.predict(EpisodeInput({}, {}))["pub"][2]
    assert m.decisions["pub"]["assigned"]
    np.testing.assert_array_equal(np.argmax(out, axis=1), np.arange(50))
    dup = clean.copy()
    dup[25:] = dup[:25]  # every candidate of the first half answers two questions
    m = AssignPlayer(Fixed(dup), "fixed")
    out = m.predict(EpisodeInput({}, {}))["pub"][2]
    assert not m.decisions["pub"]["assigned"]
    np.testing.assert_array_equal(out, dup)
    assert AssignPlayer(Fixed(dup), "fixed", mode="on").predict(
        EpisodeInput({}, {}))["pub"][2].shape == dup.shape


def test_snorm_marks_down_a_common_face():
    rng = np.random.default_rng(2)
    s = rng.normal(0, 1, (40, 40)) + np.eye(40) * 2.0
    s[:, 7] += 1.5  # candidate 7 looks like every question
    s[3, 7] = s[3, 3] + 0.1  # and narrowly beats question 3's own answer
    assert np.argmax(s[3]) == 7
    assert np.argmax(snorm_scores(s, 10)[3]) == 3
    # no forcing: a candidate may still be first for two questions
    t = np.eye(6) * 3.0
    t[1] = t[0]
    assert (np.argmax(snorm_scores(t, 3), axis=1) == 0).sum() == 2


def test_snorm_matches_the_reference_and_full_version():
    rng = np.random.default_rng(3)
    s = rng.normal(0, 1, (30, 25))
    zr = (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)
    zc = (s - s.mean(0, keepdims=True)) / (s.std(0, keepdims=True) + 1e-9)
    np.testing.assert_allclose(snorm_scores(s, None), 0.5 * (zr + zc))
    np.testing.assert_allclose(snorm_scores(s, 1000), snorm_scores(s, None))


def test_snorm_floors_a_flat_top():
    # a candidate whose top-k scores are all equal: the floored standard deviation keeps it finite
    s = np.zeros((11, 3))
    s[:10, 0] = 10.0
    s[10] = [8.0, 7.0, 0.0]
    out = snorm_scores(s, 10)
    assert np.isfinite(out).all() and np.abs(out).max() < 1e3
    # unchanged wherever no standard deviation is below the floor
    rng = np.random.default_rng(4)
    r = rng.normal(0, 1, (50, 40))
    zr = -np.sort(-r, axis=1)[:, :10]
    zc = -np.sort(-r, axis=0)[:10, :]
    ref = 0.5 * ((r - zr.mean(1, keepdims=True)) / (zr.std(1, keepdims=True) + 1e-9)
                 + (r - zc.mean(0, keepdims=True)) / (zc.std(0, keepdims=True) + 1e-9))
    np.testing.assert_array_equal(snorm_scores(r, 10), ref)


def test_snorm_rejects_bad_input():
    import pytest

    with pytest.raises(ValueError):
        snorm_scores(np.zeros((3, 3)), 0)
    with pytest.raises(ValueError):
        snorm_scores(np.array([[0.0, np.nan]]), 1)
    assert snorm_scores(np.zeros((0, 5)), 10).shape == (0, 5)
    np.testing.assert_array_equal(snorm_scores(np.ones((4, 4)), 2), np.zeros((4, 4)))


def test_snorm_player_wraps_a_member():
    from aicup_go.player.assign import SnormPlayer

    rng = np.random.default_rng(5)
    s = rng.normal(0, 1, (12, 12))
    m = SnormPlayer(Fixed(s), "fixed", k=4)
    out = m.predict(EpisodeInput({}, {}))
    np.testing.assert_array_equal(out["pub"][2], snorm_scores(s, 4))
    assert out["pub"][0] == Fixed(s).predict(EpisodeInput({}, {}))["pub"][0]
    assert m.params()["k"] == 4 and m.params()["member"]["method"] == "fixed"
