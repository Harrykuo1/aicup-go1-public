"""The level-conditioned move model (one network for every level), without a GPU."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import torch

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.bench.roles import PackedStrings
from aicup_go.common.windows import style_windows
from aicup_go.rank.levelnet import IN_PLANES, N_LEVELS, LevelNet, split_windows
from aicup_go.rank.levelnet2 import (
    BothSidesRank,
    LevelNet2,
    PlayerBatches,
    exam_groups,
    fit_both,
    fit_both_sized,
    game_sums,
    sized_params,
)
from aicup_go.submit.formats import Question

FIXTURE = Path(__file__).parent / "fixtures" / "sample_train_A.csv"
SGF = "(;SZ[19];B[pd];W[dp];B[];W[aa];B[qc];W[cc])"


def windows():
    return torch.from_numpy(split_windows(style_windows(SGF, "B", 0, 100))[0]).float()


def test_one_head_for_every_level():
    torch.manual_seed(0)
    net = LevelNet2(channels=8, blocks=1, level_dim=4).eval()
    x = windows()
    out = net.all_levels(x)
    assert out.shape == (len(x), N_LEVELS, 362)
    # the modulation starts at zero: every level starts from the shared model
    assert torch.allclose(out[:, 0], out[:, 5])
    with torch.no_grad():
        net.film_level.weight.normal_()
    out = net.all_levels(x)
    for lv in (0, 7):
        assert torch.allclose(out[:, lv], net(x, torch.full((len(x),), lv)), atol=1e-6)
    assert not torch.allclose(out[:, 0], out[:, 7])


def test_player_part_is_off_when_dropped():
    torch.manual_seed(0)
    net = LevelNet2(channels=8, blocks=1, level_dim=4, players=3, player_dim=2).eval()
    with torch.no_grad():
        net.film_player.weight.normal_()
    x = windows()
    lv = torch.zeros(len(x), dtype=torch.long)
    pl = torch.full((len(x),), 2)
    base = net(x, lv)
    assert torch.allclose(net(x, lv, pl, torch.zeros(len(x))), base)
    assert not torch.allclose(net(x, lv, pl, torch.ones(len(x))), base)


def test_both_sides_are_scored():
    net = LevelNet2(channels=8, blocks=1, level_dim=4).eval()
    s = game_sums(net, SGF, "B", torch.device("cpu"))
    assert s.shape == (2, N_LEVELS) and np.all(s < 0)


def test_opponent_weight_follows_the_information():
    rng = np.random.default_rng(0)
    sums, owner, level = {}, {}, {}
    for p in range(60):
        lv = p % N_LEVELS
        level[f"p{p}"] = lv
        for g in range(20):
            own = rng.normal(0, 1, N_LEVELS)
            own[lv] += 1.0
            opp = rng.normal(0, 1, N_LEVELS)
            opp[lv] += 1.0
            sums[p * 100 + g], owner[p * 100 + g] = np.stack([own, opp]), f"p{p}"
    w, _, info = fit_both(sums, owner, level, 0)
    assert info["questions"] > 0 and w > 0
    noise = {g: np.stack([s[0], rng.normal(0, 1, N_LEVELS)]) for g, s in sums.items()}
    w0, _, _ = fit_both(noise, owner, level, 0)
    assert w0 < w


def test_batches_carry_players_and_repeat():
    with open(FIXTURE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    sgfs = PackedStrings([r["sgf_content"] for r in rows])
    colors = np.array([r["color"] for r in rows])
    by_level = [np.array([i for i in range(20) if i % N_LEVELS == lv]) for lv in range(N_LEVELS)]
    player_of = np.arange(len(rows)) % 4
    cfg = {"games": 6, "moves": 3, "player_drop": 0.5}
    a = list(PlayerBatches(sgfs, colors, by_level, player_of, cfg, steps=2, seed=0))
    b = list(PlayerBatches(sgfs, colors, by_level, player_of, cfg, steps=2, seed=0))
    x, _, _, pl, keep = a[0]
    assert x.shape == (18, IN_PLANES, 19, 19) and pl.shape == (18,) and keep.shape == (18,)
    assert all(torch.equal(u, v) for p, q in zip(a, b) for u, v in zip(p, q))


def test_predictor_for_both_kinds(tmp_path):
    with open(FIXTURE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    qs = [Question("pub_q_0001", tuple(r["sgf_content"] for r in rows[:3]),
                   tuple(r["color"] for r in rows[:3]))]
    torch.manual_seed(0)
    v1 = tmp_path / "v1.pth"
    torch.save({"kind": "v1", "config": {"channels": 8, "blocks": 1},
                "state_dict": LevelNet(8, 1).state_dict(), "temperature": 50.0, "w_opp": 0.5}, v1)
    v2 = tmp_path / "v2.pth"
    cfg = {"channels": 8, "blocks": 1, "level_dim": 4, "player_dim": 2}
    torch.save({"kind": "v2", "config": cfg, "players": 3,
                "state_dict": LevelNet2(8, 1, 4, 3, 2).state_dict(), "temperature": 50.0,
                "w_opp": 0.25}, v2)
    for path in (v1, v2):
        m = BothSidesRank(str(path), processes=1)
        qids, p = m.predict(EpisodeInput({"pub": qs}, {}))["pub"]
        assert qids == ["pub_q_0001"] and p.shape == (1, N_LEVELS)
        assert np.isclose(p.sum(), 1.0)


def test_exam_groups_are_one_colour_and_disjoint():
    owner = {g: f"p{g % 3}" for g in range(60)}
    colour = {g: "B" if g % 2 else "W" for g in range(60)}
    groups = exam_groups(owner, colour, 5, seed=0)
    seen = [g for _, gs in groups for g in gs]
    assert len(seen) == len(set(seen)) and groups
    for p, gs in groups:
        assert len(gs) == 5 and {owner[g] for g in gs} == {p} and len({colour[g] for g in gs}) == 1


def test_sized_fit_trusts_the_opponent_more_in_bigger_questions():
    """Own moves carry a bias shared by all of one player's games; opponents are new people every
    game, so their noise averages out: the bigger the question, the more the opponent is worth."""
    rng = np.random.default_rng(0)
    sums, owner, colour, level = {}, {}, {}, {}
    for p in range(200):
        lv = p % N_LEVELS
        level[f"p{p}"] = lv
        bias = rng.normal(0, 1.5, N_LEVELS)
        for g in range(40):
            own = bias + rng.normal(0, 1, N_LEVELS)
            own[lv] += 1.0
            opp = rng.normal(0, 2, N_LEVELS)
            opp[lv] += 1.0
            key = p * 100 + g
            sums[key], owner[key], colour[key] = np.stack([own, opp]), f"p{p}", "BW"[g % 2]
    fits = fit_both_sized(sums, owner, colour, level, 0, w_grid=tuple(0.25 * i for i in range(25)))
    assert all(fits[k][2]["questions"] > 0 for k in (5, 20))
    assert fits[20][0] > fits[5][0]


def test_sized_weights_in_the_predictor(tmp_path):
    sized = {5: (1.0, 10.0), 20: (4.0, 40.0)}
    assert sized_params(sized, 10) == (2.0, 20.0)
    assert sized_params(sized, 3) == (1.0, 10.0) and sized_params(sized, 25) == (4.0, 40.0)
    with open(FIXTURE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    qs = [Question("pub_q_0001", tuple(r["sgf_content"] for r in rows[:3]),
                   tuple(r["color"] for r in rows[:3]))]
    torch.manual_seed(0)
    path = tmp_path / "sized.pth"
    torch.save({"kind": "v1", "config": {"channels": 8, "blocks": 1},
                "state_dict": LevelNet(8, 1).state_dict(), "temperature": 50.0, "w_opp": 0.5,
                "sized": {5: [0.0, 10.0], 20: [2.0, 30.0]}}, path)
    m = BothSidesRank(str(path), processes=1)
    assert m.weights(3) == (0.0, 10.0)
    _, p = m.predict(EpisodeInput({"pub": qs}, {}))["pub"]
    own = sum(m.cache[(s, c)][0] for s, c in zip(qs[0].sgfs, qs[0].colors)) / 10.0
    want = np.exp(own - own.max())
    np.testing.assert_allclose(p[0], want / want.sum(), rtol=1e-10)
    assert m.params()["sized"] == {"5": [0.0, 10.0], "20": [2.0, 30.0]}


def test_insurance_in_the_predictor(tmp_path):
    """The opponent insurance in the predictor: with no rule firing the answers are the plain
    ones; without the held-out file the option refuses to start."""
    with open(FIXTURE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    qs = [Question(f"pub_q_{i:04d}", tuple(r["sgf_content"] for r in rows[i:i + 5]),
                   tuple(rows[i]["color"] for _ in range(5))) for i in range(0, 15, 5)]
    torch.manual_seed(0)
    path = tmp_path / "final_model.pth"
    torch.save({"kind": "v1", "config": {"channels": 8, "blocks": 1},
                "state_dict": LevelNet(8, 1).state_dict(), "temperature": 50.0, "w_opp": 0.5,
                "sized": {5: [1.0, 50.0], 20: [2.0, 80.0]}}, path)
    with pytest.raises(SystemExit):
        BothSidesRank(str(path), processes=1, insurance=True)
    rng = np.random.default_rng(0)
    n = 2000
    lv = rng.integers(0, N_LEVELS, n // 20).repeat(20)
    own = -0.5 * (np.arange(N_LEVELS)[None, :] - lv[:, None]) ** 2 + rng.normal(0, 1, (n, 10))
    opp = -0.5 * (np.arange(N_LEVELS)[None, :] - lv[:, None]) ** 2 + rng.normal(0, 1, (n, 10))
    np.savez_compressed(tmp_path / "held_out_sums.npz", row=np.arange(n),
                        player=np.array([f"p{i // 20}" for i in range(n)]),
                        colour=np.array(["BW"[(i // 10) % 2] for i in range(n)]),
                        level=lv, own=own, opp=opp)
    plain = BothSidesRank(str(path), processes=1)
    insured = BothSidesRank(str(path), processes=1, insurance=True)
    _, p0 = plain.predict(EpisodeInput({"pub": qs}, {}))["pub"]
    _, p1 = insured.predict(EpisodeInput({"pub": qs}, {}))["pub"]
    d = insured.decisions["pub"]
    assert set(d) >= {"excess", "spread", "agreement", "shift", "down", "drop"}
    if not (d["shift"] or d["down"] or d["drop"]):
        np.testing.assert_allclose(p1, p0, rtol=1e-10)
    assert "insurance" in insured.params() and "insurance" not in plain.params()
