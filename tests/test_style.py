"""Reference point P-A without a GPU: windows, GE2E loss, batches, inference."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import torch

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.bench.roles import PackedStrings
from aicup_go.common.repro import derive_seed
from aicup_go.common.windows import HISTORY, PLANES, own_moves_in, style_windows
from aicup_go.player.style import (
    StyleBatches,
    StyleNet,
    StylePlayer,
    game_windows,
    ge2e_loss,
    lr_factor,
    opening_neighbours,
)
from aicup_go.submit.formats import CandidateGame, Question

FIXTURE = Path(__file__).parent / "fixtures" / "sample_train_A.csv"
SGF = "(;SZ[19];B[pd];W[dp];B[];W[aa];B[qc])"


def test_windows_show_history_colour_and_move():
    w = style_windows(SGF, "B")
    assert w.shape == (3, PLANES, 19, 19) and own_moves_in(SGF, "B", 0, 60) == 3
    first = w[0]
    assert first[:2 * HISTORY].sum() == 0  # empty boards before the game
    assert first[2 * HISTORY].all()  # colour plane: Black
    assert first[2 * HISTORY + 1, 18 - 3, 15] == 1 and first[2 * HISTORY + 1].sum() == 1  # pd
    second = w[1]  # before the pass: Black at pd, White at dp
    assert second[HISTORY - 1, 18 - 3, 15] == 1  # own stones, latest position
    assert second[2 * HISTORY - 1, 18 - 15, 3] == 1  # opponent stones, latest position
    assert second[2 * HISTORY + 1].sum() == 0  # a pass has no move plane
    white = style_windows(SGF, "W")
    assert len(white) == 2 and not white[:, 2 * HISTORY].any()


def test_window_range_and_picks():
    assert len(style_windows(SGF, "B", lo=1)) == 2  # own moves at plies 2 and 4
    assert len(style_windows(SGF, "B", lo=0, hi=3)) == 2
    assert own_moves_in(SGF, "B", 1, 3) == 1
    picked = style_windows(SGF, "B", picks={0, 2})
    full = style_windows(SGF, "B")
    assert np.array_equal(picked, full[[0, 2]])
    assert style_windows(SGF, "B", lo=10).shape == (0, PLANES, 19, 19)


def test_ge2e_prefers_separated_players():
    torch.manual_seed(0)
    centers = torch.nn.functional.normalize(torch.randn(8, 16), dim=-1)
    tight = torch.nn.functional.normalize(
        centers[:, None, :] + 0.05 * torch.randn(8, 4, 16), dim=-1)
    random = torch.nn.functional.normalize(torch.randn(8, 4, 16), dim=-1)
    scale = torch.tensor(10.0)
    loss_t, acc_t = ge2e_loss(tight, scale)
    loss_r, _ = ge2e_loss(random, scale)
    assert loss_t < loss_r and acc_t == 1.0
    scale = torch.tensor(10.0, requires_grad=True)
    loss, _ = ge2e_loss(random.requires_grad_(), scale)
    loss.backward()
    assert scale.grad is not None


def test_ge2e_same_game_left_out_of_own_centroid():
    torch.manual_seed(1)
    e = torch.nn.functional.normalize(torch.randn(3, 6, 8, dtype=torch.float64), dim=-1)
    scale = torch.tensor(10.0, dtype=torch.float64)
    # every row its own game: the same loss as without the mask
    distinct = torch.eye(6, dtype=torch.bool).expand(3, 6, 6)
    assert torch.allclose(ge2e_loss(e, scale)[0], ge2e_loss(e, scale, distinct)[0])
    # player 0's rows 0 and 1 the same game (as --ext-short's repeated references): with the
    # mask, row 0's own centroid holds rows 2..5 only, so copying row 0 into row 1 changes nothing
    gid = torch.arange(6).expand(3, 6).clone()
    gid[0, 1] = 0
    same = gid[:, :, None] == gid[:, None, :]
    dup = e.clone()
    dup[0, 1] = e[0, 0]
    own0 = torch.nn.functional.normalize(dup[0, 2:].mean(0), dim=-1)
    loss_mask, _ = ge2e_loss(dup, scale, same)
    # the masked own centroid of rows 0 and 1 is rows 2..5's mean (the arithmetic of ge2e_loss)
    total = dup.sum(1)
    drop = torch.einsum("pgh,phd->pgd", same.to(dup.dtype), dup)
    left = (6 - same.sum(-1)).to(dup.dtype)[..., None]
    own = torch.nn.functional.normalize((total[:, None, :] - drop) / left, dim=-1)
    assert torch.allclose(own[0, 0], own0) and torch.allclose(own[0, 1], own0)
    # without the mask the copy sits in row 0's own centroid: an easier positive
    loss_plain, _ = ge2e_loss(dup, scale)
    assert loss_plain < loss_mask


def test_lr_schedule():
    assert lr_factor(0, 100, 10) == pytest.approx(0.1)
    assert lr_factor(10, 100, 10) == pytest.approx(1.0)
    assert lr_factor(99, 100, 10) < 0.01


def fixture_rows():
    with open(FIXTURE, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_batches_have_distinct_players_and_fixed_shape():
    rows = fixture_rows()
    sgfs = PackedStrings([r["sgf_content"] for r in rows])
    colors = np.array([r["color"] for r in rows])
    groups = [np.arange(i, 20, 4) for i in range(4)]
    cfg = {"lo": 0, "span": 60, "players": 3, "games": 2, "moves": 5}
    ds = StyleBatches(sgfs, colors, groups, cfg, steps=2, seed=0)
    batches = list(ds)
    assert len(batches) == 2 and batches[0].shape == (3, 2, 5, PLANES, 19, 19)
    again = list(StyleBatches(sgfs, colors, groups, cfg, steps=2, seed=0))
    assert all(torch.equal(a, b) for a, b in zip(batches, again))


def plain_batch(sgfs, colors, groups, cfg, rng):
    """The batch as P-A was first trained, written out again."""
    lo, hi = cfg["lo"], cfg["lo"] + cfg["span"]
    x = np.empty((cfg["players"], cfg["games"], cfg["moves"], PLANES, 19, 19), dtype=np.uint8)
    for i, j in enumerate(rng.choice(len(groups), cfg["players"], replace=False)):
        for g, r in enumerate(rng.choice(groups[j], cfg["games"], replace=False)):
            x[i, g] = game_windows(sgfs[r], str(colors[r]), lo, hi, cfg["moves"], rng)
    return x


def fixture_batches():
    rows = fixture_rows()
    sgfs = PackedStrings([r["sgf_content"] for r in rows])
    colors = np.array([r["color"] for r in rows])
    groups = [np.arange(i, 20, 4) for i in range(4)]
    cfg = {"lo": 0, "span": 60, "players": 3, "games": 2, "moves": 5}
    return sgfs, colors, groups, cfg


def test_options_off_give_the_original_batches():
    sgfs, colors, groups, cfg = fixture_batches()
    got = list(StyleBatches(sgfs, colors, groups, cfg, steps=3, seed=0, mask_rate=0.0,
                            neighbours=np.array([[1], [0], [3], [2]]), hard_share=0.0))
    rng = np.random.default_rng(derive_seed(0, "pa-batches", 0))
    for b in got:
        assert np.array_equal(b.numpy(), plain_batch(sgfs, colors, groups, cfg, rng))


def test_masking_keeps_the_moves_board_and_move_plane():
    sgfs, colors, groups, cfg = fixture_batches()
    plain = list(StyleBatches(sgfs, colors, groups, cfg, steps=2, seed=0))
    masked = list(StyleBatches(sgfs, colors, groups, cfg, steps=2, seed=0, mask_rate=1.0))
    changed = False
    for p, m in zip(plain, masked):
        p, m = p.numpy(), m.numpy()
        for plane in (HISTORY - 1, 2 * HISTORY - 1, 2 * HISTORY, 2 * HISTORY + 1):
            assert np.array_equal(p[:, :, :, plane], m[:, :, :, plane])  # board, colour, move
        for base in (0, HISTORY):  # every history frame is either kept or the current board
            cur = p[:, :, :, base + HISTORY - 1:base + HISTORY]
            hist, orig = m[:, :, :, base:base + HISTORY], p[:, :, :, base:base + HISTORY]
            same = (hist == orig).all(axis=(4, 5)) | (hist == cur).all(axis=(4, 5))
            assert same.all()
        changed |= not np.array_equal(p, m)
    assert changed


def test_opening_neighbours_pick_matching_openings():
    a = "(;SZ[19];B[pd];W[dp];B[pp];W[dd])"
    b = "(;SZ[19];B[dd];W[pp];B[dp];W[pd])"
    sgfs = PackedStrings([a, a, b, b, a, b])
    colors = np.array(["B"] * 6)
    groups = [np.array([0]), np.array([2]), np.array([1, 4]), np.array([3, 5])]
    nb, cos, cos_all = opening_neighbours(sgfs, colors, groups, top=1)
    assert nb[:, 0].tolist() == [2, 3, 0, 1]
    assert np.allclose(cos, 1.0) and cos_all == pytest.approx(1 / 3)


def test_hard_share_puts_look_alikes_together():
    sgfs, colors, groups, cfg = fixture_batches()
    groups = [np.arange(20)] * 12
    neighbours = np.array([[(i // 3) * 3 + (i + d) % 3 for d in (1, 2)] for i in range(12)])
    ds = StyleBatches(sgfs, colors, groups, {**cfg, "players": 6}, steps=1, seed=0,
                      neighbours=neighbours, hard_share=0.5, hard_group=3)
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = ds.players(rng)
        assert len(p) == 6 and len(set(p)) == 6
        assert len({j // 3 for j in p[:3]}) == 1  # the first group: one family of look-alikes


def test_style_player_ranks_candidates(tmp_path):
    rows = fixture_rows()
    torch.manual_seed(0)
    cfg = {"lo": 0, "span": 60, "channels": 8, "blocks": 1, "dim": 16}
    net = StyleNet(cfg["channels"], cfg["blocks"], cfg["dim"])
    path = tmp_path / "final_model.pth"
    torch.save({"config": cfg, "state_dict": net.state_dict()}, path)
    m = StylePlayer(str(path), processes=1)
    cands = [CandidateGame(f"g{i}", f"p{i % 4}", r["sgf_content"], r["color"])
             for i, r in enumerate(rows)]
    q = Question("pub_q_0", (rows[0]["sgf_content"],), (rows[0]["color"],))
    cands_out, qids, s = m.predict(EpisodeInput({"pub": [q]}, {"pub": cands}))["pub"]
    assert cands_out == ["p0", "p1", "p2", "p3"] and qids == ["pub_q_0"]
    assert s.shape == (1, 4) and np.all(np.abs(s) <= 1 + 1e-9)
    assert m.params()["lo"] == 0


def test_span_option_keeps_the_moves_and_the_board():
    sgfs, colors, groups, cfg = fixture_batches()
    cfg = {**cfg, "span": 200}
    plain = list(StyleBatches(sgfs, colors, groups, cfg, steps=2, seed=0))
    span = list(StyleBatches(sgfs, colors, groups, cfg, steps=2, seed=0, span_rate=1.0,
                             span_lo=0.5, span_hi=0.9))
    changed = False
    for p, m in zip(plain, span):
        p, m = p.numpy(), m.numpy()
        for plane in (HISTORY - 1, 2 * HISTORY - 1, 2 * HISTORY, 2 * HISTORY + 1):
            assert np.array_equal(p[:, :, :, plane], m[:, :, :, plane])
        changed |= not np.array_equal(p, m)
    assert changed


def test_wl_net_loads_the_level_trunk_and_reads_the_move(tmp_path):
    """The level network's weights load into the wl arch, and the head sees the move."""
    from aicup_go.player.style import WL_FEATS, WLStyleNet, build_net, load_wl_trunk
    from aicup_go.rank.levelnet import LevelNet

    torch.manual_seed(0)
    level = LevelNet(channels=8, blocks=1)
    path = tmp_path / "wl.pth"
    torch.save({"config": {}, "state_dict": level.state_dict()}, path)
    net = WLStyleNet(channels=8, blocks=1, dim=4, hidden=6)
    names = load_wl_trunk(net, str(path))
    assert "point.weight" in names and not any(n.startswith("passes") for n in names)
    assert torch.equal(net.conv_in.weight, level.conv_in.weight)
    assert not net.point.weight.requires_grad
    net.eval()
    w = torch.from_numpy(style_windows(SGF, "B")).float()
    v = net(w)
    assert v.shape == (3, 4) and torch.isfinite(v).all()
    moved = w.clone()
    moved[0, PLANES - 1] = 0
    moved[0, PLANES - 1, 0, 0] = 1  # another point played from the same position
    assert not torch.allclose(net(moved)[0], v[0])
    assert torch.allclose(net(moved)[1:], v[1:])
    with pytest.raises(ValueError):
        WLStyleNet(channels=8, blocks=1, feats=("at", "nope"))
    cfg = {"arch": "wl", "channels": 8, "blocks": 1, "dim": 4, "feats": ",".join(WL_FEATS),
           "hidden": 6}
    assert isinstance(build_net(cfg), WLStyleNet)
    assert isinstance(build_net({"channels": 8, "blocks": 1, "dim": 4}), StyleNet)
