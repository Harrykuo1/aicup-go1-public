"""Reference point R-B, network version, without a GPU."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.bench.roles import PackedStrings
from aicup_go.common.windows import style_windows
from aicup_go.rank.levelnet import (
    IN_PLANES,
    N_LEVELS,
    LevelBatches,
    LevelNet,
    LevelNetRank,
    fit_temperature,
    move_loglik,
    split_windows,
)
from aicup_go.submit.formats import Question

FIXTURE = Path(__file__).parent / "fixtures" / "sample_train_A.csv"
SGF = "(;SZ[19];B[pd];W[dp];B[];W[aa];B[qc])"


def test_targets_are_the_moves_played():
    x, t = split_windows(style_windows(SGF, "B", 0, 100))
    assert x.shape[1] == IN_PLANES
    assert list(t) == [(18 - 3) * 19 + 15, 361, (18 - 2) * 19 + 16]  # pd, pass, qc


def test_network_and_log_likelihoods():
    torch.manual_seed(0)
    net = LevelNet(channels=8, blocks=1).eval()
    w = style_windows(SGF, "B", 0, 100)
    assert net(torch.from_numpy(split_windows(w)[0]).float()).shape == (3, N_LEVELS, 362)
    ll = move_loglik(net, w, torch.device("cpu"))
    assert ll.shape == (3, N_LEVELS) and np.all(ll < 0)


def test_temperature_prefers_sharp_when_sums_are_informative():
    rng = np.random.default_rng(0)
    game_ll, owner, level = {}, {}, {}
    for p in range(40):
        lv = p % N_LEVELS
        level[f"p{p}"] = lv
        for g in range(20):
            v = rng.normal(0, 1, N_LEVELS)
            v[lv] += 3.0
            game_ll[p * 100 + g], owner[p * 100 + g] = v, f"p{p}"
    temp, info = fit_temperature(game_ll, owner, level, 0)
    assert info["questions"] > 0 and temp < 100


def test_batches_balance_levels_and_repeat():
    with open(FIXTURE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    sgfs = PackedStrings([r["sgf_content"] for r in rows])
    colors = np.array([r["color"] for r in rows])
    by_level = [np.array([i for i in range(20) if i % N_LEVELS == lv]) for lv in range(N_LEVELS)]
    cfg = {"games": 6, "moves": 3}
    a = list(LevelBatches(sgfs, colors, by_level, cfg, steps=2, seed=0))
    b = list(LevelBatches(sgfs, colors, by_level, cfg, steps=2, seed=0))
    x, t, lv = a[0]
    assert x.shape == (18, IN_PLANES, 19, 19) and t.shape == (18,) and lv.shape == (18,)
    assert all(torch.equal(u, v) for p, q in zip(a, b) for u, v in zip(p, q))


def test_predictor_gives_probabilities(tmp_path):
    with open(FIXTURE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    torch.manual_seed(0)
    cfg = {"channels": 8, "blocks": 1}
    path = tmp_path / "final_model.pth"
    torch.save({"config": cfg, "state_dict": LevelNet(8, 1).state_dict(), "temperature": 50.0},
               path)
    m = LevelNetRank(str(path), processes=1)
    qs = [Question("pub_q_1", tuple(r["sgf_content"] for r in rows[:3]),
                   tuple(r["color"] for r in rows[:3]))]
    qids, p = m.predict(EpisodeInput({"pub": qs}, {}))["pub"]
    assert qids == ["pub_q_1"] and p.shape == (1, N_LEVELS) and np.isclose(p.sum(), 1.0)


def test_cross_fitting_folds_partition_the_players():
    """Every player is held out by exactly one fold network; fold -1 (and old checkpoints
    without the key) keep the hashed share."""
    from aicup_go.rank.levelnet import fold_of, held_out, is_held_out
    players = [f"p{i:05d}" for i in range(2000)]
    for p in players:
        assert sum(is_held_out(p, {"fold": k, "folds": 5, "val_players": 0.05})
                   for k in range(5)) == 1
    counts = [sum(fold_of(p, 5) == k for p in players) for k in range(5)]
    assert min(counts) > 330 and max(counts) < 470
    old = {"val_players": 0.05}
    assert [is_held_out(p, old) for p in players] == [held_out(p, 0.05) for p in players]
    assert [is_held_out(p, {**old, "fold": -1}) for p in players] == \
        [held_out(p, 0.05) for p in players]
