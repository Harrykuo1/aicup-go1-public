"""The level network's training options, without a GPU."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from aicup_go.bench.roles import PackedStrings
from aicup_go.common.windows import HISTORY
from aicup_go.rank.levelnet import N_LEVELS, LevelBatches, LevelNet
from aicup_go.rank.levelnet_objectives import (
    MIX_START,
    NeighbourMix,
    OrdinalHeads,
    exclusion_loss,
    mask_history,
    span_mask,
)

FIXTURE = Path(__file__).parent / "fixtures" / "sample_train_A.csv"


def _data():
    with open(FIXTURE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    sgfs = PackedStrings([r["sgf_content"] for r in rows])
    colors = np.array([r["color"] for r in rows])
    by_level = [np.array([i for i in range(20) if i % N_LEVELS == lv]) for lv in range(N_LEVELS)]
    return sgfs, colors, by_level, {"games": 6, "moves": 3}


def test_masking_keeps_positions_board_and_targets():
    sgfs, colors, by_level, cfg = _data()
    plain = list(LevelBatches(sgfs, colors, by_level, cfg, steps=3, seed=0, stream=2))
    masked = list(LevelBatches(sgfs, colors, by_level, cfg, steps=3, seed=0, stream=2,
                               mask_rate=1.0, mask_span=8))
    for (x0, t0, l0), (x1, t1, l1) in zip(plain, masked):
        assert torch.equal(t0, t1) and torch.equal(l0, l1)
        cur = [HISTORY - 1, 2 * HISTORY - 1, 2 * HISTORY]  # current own, current opponent, colour
        assert torch.equal(x0[:, cur], x1[:, cur])
    assert any(not torch.equal(a[0], b[0]) for a, b in zip(plain, masked))


def test_mask_history_hides_order_only():
    x = np.zeros((1, 2 * HISTORY + 1, 19, 19), dtype=np.uint8)
    for k in range(HISTORY):  # one more own stone in every frame
        x[0, k, 0, :k + 1] = 1
    y = mask_history(x, np.random.default_rng(0), 1.0, 8)
    h = HISTORY - int(np.argmax([np.array_equal(y[0, k], x[0, HISTORY - 1])
                                 for k in range(HISTORY)]))
    assert 2 <= h <= HISTORY
    assert np.array_equal(y[0, HISTORY - 1], x[0, HISTORY - 1])
    assert np.array_equal(y[0, :HISTORY - h], x[0, :HISTORY - h])
    assert mask_history(x, np.random.default_rng(0), 0.0, 8) is x


def test_offset_continues_the_stream_and_players_come_along():
    sgfs, colors, by_level, cfg = _data()
    full = list(LevelBatches(sgfs, colors, by_level, cfg, steps=5, seed=0, stream=2))
    later = list(LevelBatches(sgfs, colors, by_level, cfg, steps=2, seed=0, stream=2, offset=3))
    assert all(torch.equal(u, v) for p, q in zip(full[3:], later) for u, v in zip(p, q))
    owner = np.arange(len(colors)) % 4
    with_p = list(LevelBatches(sgfs, colors, by_level, cfg, steps=2, seed=0, stream=2,
                               player_of=owner))
    for p, q in zip(full[:2], with_p):
        assert all(torch.equal(u, v) for u, v in zip(p, q[:3]))
        assert q[3].shape == q[1].shape and int(q[3].max()) < 4


def test_exclusion_loss_targets_far_levels():
    lv = torch.tensor([5])
    near = torch.full((1, N_LEVELS), -50.0)
    near[0, 4:7] = 0.0  # all mass on the label and its neighbours
    far = torch.zeros((1, N_LEVELS))  # mass spread everywhere
    assert exclusion_loss(near, lv) < 1e-6 < exclusion_loss(far, lv)
    lp = far.clone().requires_grad_(True)
    exclusion_loss(lp, lv).backward()
    assert lp.grad[0, 0] > 0 > lp.grad[0, 5]  # far levels pushed down, the label up


def test_neighbour_mix_starts_near_the_label_row():
    torch.manual_seed(0)  # a fixed seed keeps this random check deterministic
    mix = NeighbourMix(3)
    lp = torch.log_softmax(torch.randn(4, N_LEVELS), dim=1)
    lv, pl = torch.tensor([0, 3, 9, 5]), torch.tensor([0, 1, 2, 1])
    plain = -lp[torch.arange(4), lv].mean()
    assert abs(float(mix.nll(lp, lv, pl)) - float(plain)) < 0.2
    torch.nn.init.constant_(mix.w.weight, -60.0)
    assert abs(float(mix.nll(lp, lv, pl)) - float(plain)) < 1e-6
    torch.nn.init.constant_(mix.w.weight, MIX_START)
    assert float(mix.penalty(pl)) == 0.0


def test_label_noise_moves_a_share_of_players_one_level():
    from aicup_go.rank.levelnet import noisy_levels

    players = [f"p{i}" for i in range(4000)]
    level = {p: i % 10 for i, p in enumerate(players)}
    assert noisy_levels(players, level, 0.0, 0) == {}
    noisy = noisy_levels(players, level, 0.3, 0)
    assert abs(len(noisy) / len(players) - 0.3) < 0.03
    assert all(abs(lv - level[p]) == 1 and 0 <= lv < 10 for p, lv in noisy.items())
    assert {lv for p, lv in noisy.items() if level[p] == 0} == {1}  # inward at the ends
    assert {lv for p, lv in noisy.items() if level[p] == 9} == {8}
    assert noisy == noisy_levels(players, level, 0.3, 0)
    assert noisy != noisy_levels(players, level, 0.3, 1)


def _fixture_batches(**kw):
    with open(Path(__file__).parent / "fixtures" / "sample_train_A.csv", newline="",
              encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    sgfs = PackedStrings([r["sgf_content"] for r in rows])
    colors = np.array([r["color"] for r in rows])
    by_level = [np.array([i for i in range(20) if i % N_LEVELS == lv]) for lv in range(N_LEVELS)]
    return list(LevelBatches(sgfs, colors, by_level, {"games": 6, "moves": 4}, steps=3, seed=0,
                             stream=2, **kw))


def test_span_mask_hides_the_order_inside_one_span():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 2, (3, 2 * HISTORY + 1, 19, 19)).astype(np.uint8)
    assert span_mask(x, np.array([10, 30, 60]), np.zeros(3, int), np.array([100]), rng, 0.0,
                     0.2, 0.4) is x
    # rate 1, one game of 100 plies: find the span the generator draws, then check each window
    g = np.random.default_rng(5)
    hit, length = g.random() < 1.0, int(np.rint(g.uniform(0.2, 0.4) * 100))
    start = int(g.integers(0, 100 - length + 1))
    plies = np.array([start + 3, start + length + 2, max(start - 1, 0)])
    y = span_mask(x, plies, np.zeros(3, int), np.array([100]), np.random.default_rng(5), 1.0,
                  0.2, 0.4)
    assert hit
    for base in (0, HISTORY):
        cur = base + HISTORY - 1
        assert np.array_equal(y[0, cur], x[0, cur])  # the board stays
        assert all(np.array_equal(y[0, base + HISTORY - 1 - j], x[0, cur]) for j in (1, 2))
        assert np.array_equal(y[0, base + HISTORY - 4], x[0, base + HISTORY - 4])  # pre-span
    assert np.array_equal(y[1], x[1]) and np.array_equal(y[2], x[2])  # outside the span


def test_pair_group_options_off_and_same_positions():
    plain = _fixture_batches()
    off = _fixture_batches(groups_by_level=None, span_rate=0.0)
    assert all(torch.equal(a, b) for pa, pb in zip(plain, off) for a, b in zip(pa, pb))
    span = _fixture_batches(span_rate=1.0, span_lo=0.3, span_hi=0.6)
    changed = False
    for (xa, ta, la), (xb, tb, lb) in zip(plain, span):
        assert torch.equal(ta, tb) and torch.equal(la, lb)  # the same moves
        cur = [HISTORY - 1, 2 * HISTORY - 1, 2 * HISTORY]
        assert torch.equal(xa[:, cur], xb[:, cur])  # board and colour kept
        changed |= not torch.equal(xa, xb)
    assert changed


def test_balanced_players_draw_each_player_alike():
    with open(Path(__file__).parent / "fixtures" / "sample_train_A.csv", newline="",
              encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    sgfs = PackedStrings([r["sgf_content"] for r in rows])
    colors = np.array([r["color"] for r in rows])
    groups = [[np.array([0]), np.array(list(range(1, 20)))]] * N_LEVELS  # one tiny, one big
    ds = LevelBatches(sgfs, colors, [np.arange(20)] * N_LEVELS, {"games": 1, "moves": 1},
                      steps=1, seed=0, stream=2, groups_by_level=groups)
    rng = np.random.default_rng(0)
    picks = []
    for _ in range(400):
        ds.game(rng, 0)
        picks.append(ds.last_row == 0)
    assert 0.4 < np.mean(picks) < 0.6  # the one-game player half the time, not 1 in 20


def test_ordinal_heads_save_as_free_heads():
    torch.manual_seed(0)
    net = LevelNet(8, 1)
    net.ordinal = OrdinalHeads(8, N_LEVELS)
    with torch.no_grad():
        net.ordinal.r.normal_(0, 0.1)
        net.ordinal.gap.normal_(0, 1)
    x = torch.randn(3, net.conv_in.in_channels, 19, 19)
    net.eval()
    before = net(x)
    assert before.shape == (3, N_LEVELS, 362)
    assert float(net.ordinal.penalty()) > 0
    net.ordinal.plain(net.point, net.passes)
    del net.ordinal
    assert torch.allclose(net(x), before, atol=1e-5)


def test_discriminative_loss_prefers_the_right_level_and_neighbours_only():
    from aicup_go.rank.levelnet_objectives import discriminative_loss

    moves = 4
    lv = torch.tensor([3] * moves + [0] * moves)
    good = torch.full((2 * moves, N_LEVELS), -2.0)
    good[:moves, 3] = 0.0
    good[moves:, 0] = 0.0
    bad = torch.full((2 * moves, N_LEVELS), -2.0)
    bad[:moves, 7] = 0.0
    bad[moves:, 5] = 0.0
    one = torch.tensor(1.0)
    assert discriminative_loss(good, lv, moves, one) < discriminative_loss(bad, lv, moves, one)
    # adjacent: far levels do not compete, so a far peak costs nothing more than flat
    flat = torch.full((2 * moves, N_LEVELS), -2.0)
    a_bad = discriminative_loss(bad, lv, moves, one, adjacent=True)
    assert torch.isclose(a_bad, discriminative_loss(flat, lv, moves, one, adjacent=True))
    assert torch.isfinite(a_bad)
