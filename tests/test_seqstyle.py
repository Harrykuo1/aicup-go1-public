"""The shared sequence-style trainer. With the new parts off it must be P-A."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.bench.roles import PackedStrings
from aicup_go.common.rules import RULE_PLANES
from aicup_go.common.windows import PLANES, own_moves_in
from aicup_go.player.seqstyle import (
    DEFAULTS,
    SeqBatches,
    SeqStyleNet,
    SeqStylePlayer,
    game_sample,
)
from aicup_go.player.style import StyleBatches, StyleNet, StylePlayer
from aicup_go.submit.formats import CandidateGame, Question

FIXTURE = Path(__file__).parent / "fixtures" / "sample_train_A.csv"
SMALL = {"channels": 8, "blocks": 1, "dim": 16, "heads": 2, "layers": 1}


def fixture_rows():
    with open(FIXTURE, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cfg_of(**kw) -> dict:
    return {**DEFAULTS, **SMALL, **kw}


def style_to_seq(sd: dict) -> dict:
    """P-A's parameter names -> the shared model's (full encoder)."""
    return {("encoder.head." + k[5:]) if k.startswith("head.") else "encoder.glob." + k: v
            for k, v in sd.items()}


def test_reduction_is_pa_model():
    cfg = cfg_of()
    torch.manual_seed(3)
    pa = StyleNet(cfg["channels"], cfg["blocks"], cfg["dim"])
    torch.manual_seed(3)
    seq = SeqStyleNet(cfg)
    got = seq.state_dict()
    for k, v in style_to_seq(pa.state_dict()).items():
        assert torch.equal(got[k], v), k
    assert len(got) == len(pa.state_dict())  # nothing else: the mean reader has no weights
    pa.eval()
    seq.eval()
    x = (torch.rand(2 * 3 * 5, PLANES, 19, 19) < 0.2).to(torch.uint8)
    want = F.normalize(pa(x.float()).reshape(2 * 3, 5, -1).mean(1), dim=-1)
    ply = torch.zeros(6, 5, dtype=torch.long)
    out = seq(x.reshape(6, 5, PLANES, 19, 19), None, ply, torch.ones(6, 5, dtype=torch.bool))
    torch.testing.assert_close(F.normalize(out, dim=-1), want)


def test_reduction_draws_pa_batches():
    rows = fixture_rows()
    sgfs = PackedStrings([r["sgf_content"] for r in rows])
    colors = np.array([r["color"] for r in rows])
    groups = [np.arange(i, 20, 4) for i in range(4)]
    cfg = cfg_of(players=3, games=2, moves=5)
    pa = list(StyleBatches(sgfs, colors, groups, cfg, steps=2, seed=0))
    seq = list(SeqBatches(sgfs, colors, groups, cfg, steps=2, seed=0))
    for a, b in zip(pa, seq):
        assert torch.equal(a, b["full"]) and bool(b["mask"].all()) and "local" not in b


def test_runs_are_consecutive_own_moves_and_padded():
    rows = fixture_rows()
    rng = np.random.default_rng(0)
    for r in rows[:6]:
        n = own_moves_in(r["sgf_content"], r["color"], 0, 60)
        cfg = cfg_of(sample="run", moves=12, encoder="dual", rules=1)
        full, local, ply, mask = game_sample(r["sgf_content"], r["color"], cfg, rng)
        assert full.shape == (12, PLANES + RULE_PLANES, 19, 19)
        assert local.shape == (12, PLANES + RULE_PLANES + 1, 11, 11)
        m = int(mask.sum())
        assert m == min(n, 12) and mask[:m].all()
        assert np.all(np.diff(ply[:m]) == 2)
        cfg = cfg_of(sample="run", moves=40)
        _, _, ply, mask = game_sample(r["sgf_content"], r["color"], cfg, rng)
        assert int(mask.sum()) == n and not mask[n:].any()


def test_transformer_ignores_padding_and_reads_ply():
    torch.manual_seed(0)
    cfg = cfg_of(reader="transformer")
    net = SeqStyleNet(cfg).eval()
    x = (torch.rand(1, 6, PLANES, 19, 19) < 0.2).to(torch.uint8)
    ply = torch.arange(0, 12, 2).reshape(1, 6)
    full = net(x, None, ply, torch.ones(1, 6, dtype=torch.bool))
    pad = torch.cat([x, torch.ones(1, 3, PLANES, 19, 19, dtype=torch.uint8)], dim=1)
    mask = torch.tensor([[True] * 6 + [False] * 3])
    padded = net(pad, None, torch.cat([ply, torch.full((1, 3), 99)], dim=1), mask)
    torch.testing.assert_close(full, padded)
    moved = net(x, None, ply + 40, torch.ones(1, 6, dtype=torch.bool))
    assert not torch.allclose(full, moved)


def test_zero_init_transformer_starts_as_the_mean_reader():
    """With ``zero_init`` the untrained transformer (absolute or relative positions) gives
    exactly the mean reader's game vector; the encoder draws come first, so both models share
    them."""
    x = (torch.rand(2, 6, PLANES, 19, 19, generator=torch.Generator().manual_seed(3)) < 0.2
         ).to(torch.uint8)
    ply = torch.arange(0, 12, 2).repeat(2, 1)
    mask = torch.tensor([[True] * 6, [True] * 4 + [False] * 2])
    torch.manual_seed(0)
    want = SeqStyleNet(cfg_of()).eval()(x, None, ply, mask)
    for position in ("abs", "rel"):
        torch.manual_seed(0)
        net = SeqStyleNet(cfg_of(reader="transformer", zero_init=1, position=position)).eval()
        with torch.no_grad():
            torch.testing.assert_close(net(x, None, ply, mask), want, rtol=0, atol=0)


def test_every_encoder_runs():
    for enc in ("full", "thumb", "local", "dual"):
        for rules in (0, 1):
            cfg = cfg_of(encoder=enc, rules=rules)
            net = SeqStyleNet(cfg).eval()
            c = PLANES + (RULE_PLANES if rules else 0)
            full = torch.zeros(2, 3, c, 19, 19, dtype=torch.uint8)
            local = torch.zeros(2, 3, c + 1, 11, 11, dtype=torch.uint8)
            out = net(full if enc != "local" else None,
                      local if enc in ("local", "dual") else None,
                      torch.zeros(2, 3, dtype=torch.long), torch.ones(2, 3, dtype=torch.bool))
            assert out.shape == (2, cfg["dim"])


def test_transformer_inference_reads_chunks_like_training(tmp_path):
    """A game longer than ``moves`` is read in consecutive chunks, averaged by their sizes."""
    rows = fixture_rows()
    torch.manual_seed(0)
    cfg = cfg_of(reader="transformer", sample="run", moves=7, rules=1)
    net = SeqStyleNet(cfg).eval()
    torch.save({"config": cfg, "state_dict": net.state_dict(),
                "raw_state_dict": net.state_dict()}, tmp_path / "t.pth")
    m = SeqStylePlayer(str(tmp_path / "t.pth"), processes=1, infer="chunks")
    from aicup_go.common.rules import rule_windows
    games = [rule_windows(r["sgf_content"], r["color"], 0, 60, rules=True)
             for r in rows[:3]]
    full, _, ply = games[1]
    want, sizes = [], []
    # on the CPU: GPU convolutions round differently for different batch sizes
    dev = m.device = torch.device("cpu")
    m.model.to(dev)
    with torch.no_grad():
        for a in range(0, len(ply), 7):
            n = min(7, len(ply) - a)
            out = m.model(torch.from_numpy(full[a:a + n]).unsqueeze(0).to(dev), None,
                          torch.from_numpy(ply[a:a + n]).unsqueeze(0).to(dev),
                          torch.ones(1, n, dtype=torch.bool, device=dev))
            want.append(out[0].double().cpu().numpy() * n)
            sizes.append(n)
    got = m.vectors(games)
    v = np.sum(want, axis=0) / sum(sizes)
    np.testing.assert_allclose(got[1], v / np.linalg.norm(v), atol=1e-6)


def test_mean_reader_inference_is_pa(tmp_path):
    rows = fixture_rows()
    torch.manual_seed(0)
    cfg = cfg_of()
    pa = StyleNet(cfg["channels"], cfg["blocks"], cfg["dim"])
    torch.save({"config": cfg, "state_dict": pa.state_dict()}, tmp_path / "pa.pth")
    seq_sd = style_to_seq(pa.state_dict())
    torch.save({"config": cfg, "state_dict": seq_sd, "raw_state_dict": seq_sd},
               tmp_path / "seq.pth")
    cands = [CandidateGame(f"g{i}", f"p{i % 4}", r["sgf_content"], r["color"])
             for i, r in enumerate(rows)]
    q = Question("pub_q_0", (rows[0]["sgf_content"], rows[5]["sgf_content"]),
                 (rows[0]["color"], rows[5]["color"]))
    inp = EpisodeInput({"pub": [q]}, {"pub": cands})
    players = [StylePlayer(str(tmp_path / "pa.pth"), processes=1),
               SeqStylePlayer(str(tmp_path / "seq.pth"), processes=1)]
    for m in players:  # on the CPU: GPU convolutions round differently by batch size
        m.device = torch.device("cpu")
        m.model.to(m.device)
    a, b = (m.predict(inp)["pub"] for m in players)
    assert a[0] == b[0] and a[1] == b[1]
    np.testing.assert_allclose(a[2], b[2], atol=1e-6)


def test_transformer_player_runs(tmp_path):
    rows = fixture_rows()
    torch.manual_seed(0)
    cfg = cfg_of(reader="transformer", sample="run", moves=12, encoder="dual", rules=1)
    net = SeqStyleNet(cfg)
    torch.save({"config": cfg, "state_dict": net.state_dict(),
                "raw_state_dict": net.state_dict()}, tmp_path / "t.pth")
    m = SeqStylePlayer(str(tmp_path / "t.pth"), processes=1)
    cands = [CandidateGame(f"g{i}", f"p{i % 4}", r["sgf_content"], r["color"])
             for i, r in enumerate(rows)]
    q = Question("pub_q_0", (rows[0]["sgf_content"],), (rows[0]["color"],))
    cands_out, _, s = m.predict(EpisodeInput({"pub": [q]}, {"pub": cands}))["pub"]
    assert cands_out == ["p0", "p1", "p2", "p3"] and s.shape == (1, 4)
    assert np.all(np.abs(s) <= 1 + 1e-9) and m.params()["reader"] == "transformer"


def _cpu_player(path, **kw):
    m = SeqStylePlayer(str(path), processes=1, **kw)
    m.device = torch.device("cpu")  # GPU convolutions round differently by batch size
    m.model.to(m.device)
    return m


def test_sliding_windows_average_each_move_over_its_windows(tmp_path):
    rows = fixture_rows()
    torch.manual_seed(0)
    cfg = cfg_of(reader="transformer", sample="run", moves=7)
    net = SeqStyleNet(cfg).eval()
    torch.save({"config": cfg, "state_dict": net.state_dict(),
                "raw_state_dict": net.state_dict()}, tmp_path / "t.pth")
    from aicup_go.common.rules import rule_windows
    games = [rule_windows(r["sgf_content"], r["color"], 0, 60, rules=False) for r in rows[:3]]
    m = _cpu_player(tmp_path / "t.pth")
    got = m.vectors(games)
    full, _, ply = games[2]
    n = len(ply)
    with torch.no_grad():
        v = net.moves(torch.from_numpy(full), None)
        acc, cnt = np.zeros((n, cfg["dim"])), np.zeros(n)
        for a in range(n - 7 + 1):
            o = net.reader.tokens(v[a:a + 7][None], torch.from_numpy(ply[a:a + 7])[None],
                                  torch.ones(1, 7, dtype=torch.bool))[0].double().numpy()
            acc[a:a + 7] += o
            cnt[a:a + 7] += 1
    want = (acc / cnt[:, None]).mean(0)
    np.testing.assert_allclose(got[2], want / np.linalg.norm(want), atol=1e-6)
    alone = _cpu_player(tmp_path / "t.pth", window=1).vectors(games)[2]
    with torch.no_grad():
        o = net.reader.tokens(v[:, None], torch.from_numpy(ply)[:, None],
                              torch.ones(n, 1, dtype=torch.bool))[:, 0].double().numpy()
    want = o.mean(0)
    np.testing.assert_allclose(alone, want / np.linalg.norm(want), atol=1e-6)


def test_checks_that_leave_the_weights_alone(tmp_path):
    rows = fixture_rows()
    torch.manual_seed(0)
    cfg = cfg_of(encoder="dual", rules=1)
    net = SeqStyleNet(cfg)
    path = tmp_path / "d.pth"
    torch.save({"config": cfg, "state_dict": net.state_dict(),
                "raw_state_dict": net.state_dict()}, path)
    from aicup_go.common.rules import rule_windows
    games = [rule_windows(r["sgf_content"], r["color"], 0, 60, rules=True, crop=11)
             for r in rows[:2]]
    base = _cpu_player(path).vectors(games)
    for ablate in ("ladder", "libs", "attn"):
        m = _cpu_player(path, ablate=ablate)
        assert m.params()["ablate"] == ablate
        assert not np.allclose(m.vectors(games)[0], base[0])
    x = _cpu_player(path, ablate="libs")._ablated(games[0][0])
    assert x[:, PLANES:PLANES + 2].sum() == 0 and x[:, PLANES + 3:PLANES + 5].sum() == 0
    np.testing.assert_array_equal(x[:, PLANES + 2], games[0][0][:, 7])
    late = _cpu_player(path, lo=30, span=30)
    assert (late.lo, late.hi) == (30, 60)


def test_concat_is_two_paths_without_attention_and_reduces_to_full():
    """The control of "attend to each other": with stride 1 and the local half of the head at
    zero, the two-path model without attention is P-A's encoder (with the same planes)."""
    torch.manual_seed(1)
    cat = SeqStyleNet(cfg_of(encoder="concat", thumb=1, rules=1)).eval()
    torch.manual_seed(1)
    full = SeqStyleNet(cfg_of(rules=1)).eval()
    sd = full.state_dict()
    c = cfg_of()["channels"]
    with torch.no_grad():
        for k, v in cat.encoder.glob.state_dict().items():
            v.copy_(sd["encoder.glob." + k])
        cat.encoder.head.weight.zero_()
        cat.encoder.head.weight[:, c:] = sd["encoder.head.weight"]
        cat.encoder.head.bias.copy_(sd["encoder.head.bias"])
    x = (torch.rand(4, PLANES + RULE_PLANES, 19, 19) < 0.2).to(torch.uint8)
    loc = (torch.rand(4, PLANES + RULE_PLANES + 1, 11, 11) < 0.2).to(torch.uint8)
    torch.testing.assert_close(cat.moves(x, loc), full.moves(x, None))
