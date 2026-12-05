"""Surprise-weighted K-heads (``sur``): expected moves weighted down. The option leaves every default
call bit for bit as it was; the weighted pooling is ``kh.py``'s ``head_forward``; the cache file
gains ``<name>-sur`` heads without touching the others."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from aicup_go.player.kg_head import (
    BUCKETS,
    FEAT,
    SUR_FLOOR,
    KHeadMember,
    MoveHead,
    build_head,
    sur_weights,
)


def o1_head_forward(net, x, ply, W):
    """``kh.py``'s ``head_forward`` (one game, B weightings), copied as it is."""
    B = W.shape[0]
    mask = W > 0
    b = torch.clamp(ply // 10, 0, BUCKETS - 1)
    z = net.mlp(torch.cat([(x.float() - net.mu) / net.sd, net.ply(b)], dim=-1))  # (M, H)
    z = z[None].expand(B, -1, -1).contiguous()
    if net.blocks is not None:
        if net.pos is not None:
            z = z + net.pos(torch.clamp(ply, 0, net.pos.num_embeddings - 1))[None]
        keep = mask.clone()
        keep[:, 0] |= ~mask.any(dim=1)
        for blk in net.blocks:
            z = blk(z, keep)
    m = W[..., None]
    a = net.att(z) + torch.log(W.clamp(min=1e-12))[..., None]
    a = a.masked_fill(~mask[..., None], -1e4)
    w = torch.softmax(a, dim=1) * mask[..., None].float()
    pooled = (w[..., None] * z[:, :, None, :]).sum(1).flatten(1)
    mean = (z * m).sum(1) / m.sum(1).clamp(min=1e-12)
    return F.normalize(net.out(torch.cat([pooled, mean], dim=-1)), dim=-1)


def heads():
    torch.manual_seed(0)
    plain = MoveHead(torch.randn(FEAT) * 0.1, torch.rand(FEAT) + 0.5, hidden=32, dim=8).eval()
    torch.manual_seed(1)
    temporal = MoveHead(torch.randn(FEAT) * 0.1, torch.rand(FEAT) + 0.5, hidden=32, dim=8,
                        temporal=1).eval()
    return {"plain": plain, "temporal": temporal}


@pytest.mark.parametrize("kind", ["plain", "temporal"])
def test_weight_ones_is_the_head_bit_for_bit(kind):
    net = heads()[kind]
    g = torch.Generator().manual_seed(2)
    x = torch.randn(3, 7, FEAT, generator=g).half()
    ply = torch.randint(0, 250, (3, 7), generator=g)
    mask = torch.ones(3, 7, dtype=torch.bool)
    mask[1, 5:] = False  # padding
    mask[2, :] = False  # a game without a move
    with torch.no_grad():
        old = net(x, ply, mask)
        ones = net(x, ply, mask, weight=torch.ones(3, 7))
        twos = net(x, ply, mask, weight=torch.full((3, 7), 2.0))
    assert torch.equal(old, ones)
    # the weights' scale does not matter (up to rounding): log 2 cancels in the softmax
    assert torch.allclose(old[:2], twos[:2], atol=1e-6)


@pytest.mark.parametrize("kind", ["plain", "temporal"])
def test_weighted_head_is_o1s_forward_and_zero_is_padding(kind):
    net = heads()[kind]
    g = torch.Generator().manual_seed(3)
    m = 9
    x = torch.randn(m, FEAT, generator=g).half()
    ply = torch.arange(m) * 7
    pi = torch.rand(m, generator=g)
    W = torch.stack([torch.from_numpy(sur_weights(pi.numpy())),
                     torch.tensor([1.0, 0, 0.5, 1, 1, 0, 0.3, 1, 1])])
    with torch.no_grad():
        want = o1_head_forward(net, x, ply, W)
        got = torch.cat([net(x[None], ply[None], torch.ones(1, m, dtype=torch.bool), weight=w[None])
                         for w in W])
        # weight 0 = the move is not there (as padding, also for the temporal layer)
        keep = W[1] > 0
        dropped = net(x[keep][None], ply[keep][None], torch.ones(1, int(keep.sum()), dtype=torch.bool),
                      weight=W[1][keep][None])
    assert torch.allclose(got, want, atol=1e-6)
    assert torch.allclose(got[1], dropped[0], atol=1e-6)
    assert not torch.allclose(got[0], net(x[None], ply[None], torch.ones(1, m, dtype=torch.bool))[0],
                              atol=1e-3)


def test_sur_weights_floor_and_type():
    pi = np.array([0.0, 0.5, 0.96, 1.0, 0.2], dtype=np.float32)
    w = sur_weights(pi)
    assert w.dtype == np.float32
    assert np.array_equal(w, np.clip(1.0 - pi, 0.05, 1.0).astype(np.float32))  # as in kh.py
    assert w.min() == np.float32(SUR_FLOOR) and w.max() == 1.0


def fake_member(net, cfg, games, sur=True):
    me = KHeadMember.__new__(KHeadMember)
    me.device = "cpu"
    me.heads = {"a": (cfg, net)}
    if sur:
        me.heads["a-sur"] = ({**cfg, "sur": SUR_FLOOR}, net)
    me.extras = {}
    me.reader = SimpleNamespace(iter_games=games)
    me.cache = {n: {} for n in me.heads}
    return me


def test_embed_gives_the_sur_vector_and_leaves_the_head_alone():
    net = heads()["temporal"]
    cfg = {"head": "move", "dim": 8, "cap": 20}
    rng = np.random.default_rng(4)
    xs = [rng.normal(size=(n, FEAT)).astype(np.float32) for n in (30, 12)]
    plys = [np.arange(len(x)) * 2 for x in xs]
    pis = [rng.uniform(size=len(x)).astype(np.float32) for x in xs]
    jobs = [("(;a)", "B"), ("(;b)", "W")]

    def with_pi(todo):
        for gi, _ in enumerate(todo):
            yield gi, xs[gi], plys[gi], pis[gi]

    def without_pi(todo):
        for gi, _ in enumerate(todo):
            yield gi, xs[gi], plys[gi]

    both = fake_member(net, cfg, with_pi)
    both.embed(jobs)
    plain = fake_member(net, cfg, without_pi, sur=False)
    plain.embed(jobs)
    for gi, job in enumerate(sorted(jobs)):
        assert np.array_equal(both.cache["a"][job], plain.cache["a"][job])
        m = min(len(xs[gi]), cfg["cap"])
        with torch.no_grad():
            want = net(torch.from_numpy(xs[gi][:m].astype(np.float16))[None],
                       torch.from_numpy(plys[gi][:m])[None], torch.ones(1, m, dtype=torch.bool),
                       weight=torch.from_numpy(sur_weights(pis[gi][:m]))[None])[0]
        assert np.array_equal(both.cache["a-sur"][job], want.double().numpy())
        assert not np.allclose(both.cache["a-sur"][job], both.cache["a"][job], atol=1e-4)


def head_file(path: Path, head: str = "move") -> Path:
    torch.manual_seed(0)
    cfg = {"head": head, "hidden": 16, "dim": 8, "refs": 10, "cap": 64, "maxply": 160}
    net = build_head(cfg, torch.zeros(FEAT if head == "move" else 2 * FEAT),
                     torch.ones(FEAT if head == "move" else 2 * FEAT))
    torch.save({"config": cfg, "state_dict": net.state_dict()}, path)
    return path


def test_member_sur_option(tmp_path):
    ck = str(head_file(tmp_path / "h.pth"))
    av = str(head_file(tmp_path / "a.pth", head="avg"))
    plain = KHeadMember({"h": ck}, processes=1, device="cpu")
    assert list(plain.heads) == ["h"] and plain.reader.pi is False
    m = KHeadMember({"h": ck, "g": ck}, processes=1, device="cpu", sur=["all"])
    assert list(m.heads) == ["h", "g", "h-sur", "g-sur"] and m.reader.pi is True
    assert m.heads["h-sur"][0] == {**m.heads["h"][0], "sur": SUR_FLOOR}
    assert m.heads["h-sur"][1] is m.heads["h"][1] and m.paths["h-sur"] == ck
    assert set(m.cache) == {"h", "g", "h-sur", "g-sur", *m.extras}
    assert KHeadMember({"h": ck}, device="cpu", sur=["h"]).reader.pi is True
    with pytest.raises(ValueError, match="not a move head"):
        KHeadMember({"h": ck, "a": av}, device="cpu", sur=["a"])
    with pytest.raises(ValueError, match="not a move head"):
        KHeadMember({"h": ck}, device="cpu", sur=["x"])
    assert list(KHeadMember({"h": ck, "a": av}, device="cpu", sur=["all"]).heads) == ["h", "a", "h-sur"]


# ---- with KataGo's Human SL (slow; skipped without the assets) ----------------------------------

def _assets() -> bool:
    from aicup_go.katago.humannet import CKPT, KATAGO_PY

    return Path(KATAGO_PY).exists() and Path(CKPT).exists()


@pytest.mark.slow
@pytest.mark.skipif(not _assets(), reason="KataGo Human SL assets not present")
def test_reader_pi_reads_the_same_x(tmp_path, monkeypatch):
    from test_kg_lr import episode

    from aicup_go.player.kg_head import MoveReader

    monkeypatch.setenv("PYTHONHASHSEED", "0")
    inp = episode()
    jobs = sorted({(g.sgf, g.color) for g in inp.candidates["pub"]})[:4]
    old = list(MoveReader(maxply=160, processes=1, device="cpu").iter_games(jobs))
    new = list(MoveReader(maxply=160, processes=1, device="cpu", pi=True).iter_games(jobs))
    assert [len(r) for r in old] == [3] * len(old) and [len(r) for r in new] == [4] * len(new)
    for (g0, x0, p0), (g1, x1, p1, pa) in zip(old, new):
        assert g0 == g1 and np.array_equal(x0, x1) and np.array_equal(p0, p1)
        assert pa.dtype == np.float32 and len(pa) == len(p1) and (pa > 0).all() and (pa <= 1).all()


@pytest.mark.slow
@pytest.mark.skipif(not _assets(), reason="KataGo Human SL assets not present")
def test_cache_sur_adds_heads_and_keeps_the_file_otherwise(tmp_path, monkeypatch):
    from test_kg_lr import episode

    from aicup_go.bench.layout import candidates_file, player_test_file
    from aicup_go.player.kg_head import KHeadCached, cache_main
    from aicup_go.submit.formats import Question, write_candidates, write_questions

    monkeypatch.setenv("PYTHONHASHSEED", "0")
    inp = episode()
    for pool in ("pub", "priv"):
        write_candidates(tmp_path / candidates_file(pool), inp.candidates["pub"])
        write_questions(tmp_path / player_test_file(pool),
                        [Question(f"{pool}_q_0", q.sgfs, q.colors) for q in inp.questions["pub"]])
    torch.manual_seed(0)
    cfg = {"head": "move", "hidden": 16, "dim": 8, "refs": 10, "cap": 64, "maxply": 160}
    net = build_head(cfg, torch.zeros(FEAT), torch.ones(FEAT))
    ck = tmp_path / "head.pth"
    torch.save({"config": cfg, "state_dict": net.state_dict()}, ck)
    args = ["--test-dir", str(tmp_path), "--processes", "1", "--device", "cpu", "--ckpt", f"h={ck}"]
    assert cache_main([*args, "--out", str(tmp_path / "plain.npz")]) == 0
    assert cache_main([*args, "--sur", "all", "--out", str(tmp_path / "sur.npz")]) == 0
    a, b = np.load(tmp_path / "plain.npz"), np.load(tmp_path / "sur.npz")
    assert list(a["head_names"]) == ["h"] and list(b["head_names"]) == ["h", "h-sur"]
    for k in ("keys", "x", "settings", "head_0"):
        assert np.array_equal(a[k], b[k]), k
    assert list(b["head_sha256"]) == [a["head_sha256"][0]] * 2
    assert not np.allclose(b["head_0"], b["head_1"], atol=1e-4)
    s = json.loads(str(b["settings"]))
    assert s == json.loads(str(a["settings"]))
    sur = KHeadCached(str(tmp_path / "sur.npz"), "h-sur", str(ck)).predict(inp)
    assert np.isfinite(sur["pub"][2]).all()

