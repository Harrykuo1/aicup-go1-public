"""`kg_head train --ext-holdout-split`：每位候選遮掉官方留一盤某一組題（k2s0、k3s0 …）的題目盤。

- 題目盤的位置＝official_check 的 `query_positions` 同一組抽樣（每池各自，候選在池內的序號）；
- `k1f<f>` 和 `--ext-holdout f` 留下同一批盤、練出逐位相同的權重；
- 不給這個選項時，`Moves` 與 `train` 的路徑完全沒變（`moves_meta` 沒有新欄位）；
- 和 `--ext-holdout` 一起給、候選不是 10 盤、不是 test-extract 的資料夾、名字錯 → 停。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from aicup_go.player.kg_head import FEAT, WIDTH, Moves, split_places, train

ROOT = Path(__file__).resolve().parents[1]


def _a0259():
    if "a0259_for_split_test" not in sys.modules:
        spec = importlib.util.spec_from_file_location("a0259_for_split_test",
                                                      ROOT / "analysis" / "A0259_official_check.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["a0259_for_split_test"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["a0259_for_split_test"]


def _moves_dir(d, players=5, games=8, length=12):
    d.mkdir()
    rng = np.random.default_rng(3)
    n = players * games
    np.save(d / "moves.npy", rng.normal(size=(n * length, FEAT)).astype(np.float16))
    np.save(d / "ply.npy", np.tile(np.arange(length) * 2, n).astype(np.int16))
    np.save(d / "offsets.npy", np.arange(0, n * length + 1, length).astype(np.int64))
    np.save(d / "avg.npy", rng.normal(size=(n, 4 * WIDTH)).astype(np.float32))
    np.save(d / "group.npy", np.repeat(np.arange(players), games))
    meta = {"role": "M_A", "mask_sha256": "x", "players": players - 1, "val": 1, "games": games,
            "seed": 0, "moves": n * length, "reader": {"maxply": 250}, "state": {}}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _test_extract_dir(base, d, pools=(3, 4), games=10, source="aicup-test"):
    """A fake ``test-extract`` dir: pools of candidates, ``games`` games each (game id order)."""
    mb = json.loads((base / "meta.json").read_text(encoding="utf-8"))
    d.mkdir()
    counts = [games] * sum(pools)
    group = np.repeat(np.arange(len(counts)), counts)
    n = len(group)
    rng = np.random.default_rng(11)
    np.save(d / "moves.npy", (rng.normal(size=(n * 12, FEAT)) + 5).astype(np.float16))
    np.save(d / "ply.npy", np.tile(np.arange(12) * 2, n).astype(np.int16))
    np.save(d / "offsets.npy", np.arange(0, n * 12 + 1, 12).astype(np.int64))
    np.save(d / "avg.npy", rng.normal(size=(n, 4 * WIDTH)).astype(np.float32))
    np.save(d / "group.npy", group)
    meta = {"source": source, "players": len(counts), "val": 0, "games": n, "reader": mb["reader"],
            "pools": [{"candidates": c} for c in pools], "state": {}}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


@pytest.mark.parametrize("name", [*(f"k1f{f}" for f in range(10)),
                                  *(f"k{k}s{s}" for k in (2, 3, 5) for s in range(3))])
def test_split_places_are_a0259_query_positions(name):
    want = _a0259().query_positions(name, 600)
    got = split_places(name, 600)
    assert got.dtype == np.int64 and np.array_equal(got, want)
    assert all(len(set(r.tolist())) == got.shape[1] for r in got)


@pytest.mark.parametrize("bad", ["k2f0", "k1s0", "k10s0", "k1f10", "k2s", "x"])
def test_split_places_refuses_bad_names(bad):
    with pytest.raises(SystemExit):
        split_places(bad, 5)


def test_moves_holdout_split_by_place_within_the_pool(tmp_path):
    """Each kept candidate loses exactly its question games of the split (its index within its pool);
    k1f<f> = --ext-holdout f; the moves' spread does not change; meta records split and places."""
    _moves_dir(tmp_path / "b")
    _test_extract_dir(tmp_path / "b", tmp_path / "e")
    dev = torch.device("cpu")
    plain = Moves(tmp_path / "b", dev, 16, ext=tmp_path / "e")
    n0, sizes = 5, (3, 4)
    for pool in (0, 1, -1):
        for name in ("k2s0", "k3s1", "k5s2"):
            m = Moves(tmp_path / "b", dev, 16, ext=tmp_path / "e", ext_pool=pool, ext_holdout_split=name)
            ids = [(p, i) for p, s in enumerate(sizes) for i in range(s) if pool in (-1, p)]
            assert len(m.games) == n0 + len(ids) and m.train == [0, 1, 2, 3, *range(n0, n0 + len(ids))]
            at = []
            for j, (p, i) in enumerate(ids):
                full = plain.games[n0 + sum(sizes[:p]) + i]
                q = split_places(name, sizes[p])[i]
                at.append(q)
                assert list(m.games[n0 + j]) == [x for k, x in enumerate(full) if k not in set(q.tolist())]
            ext = m.meta["ext"]
            assert ext["holdout split"] == name and ext["holdout games"] == int(name[1])
            assert "holdout" not in ext
            import hashlib

            assert ext["holdout places sha256"] == hashlib.sha256(np.stack(at).astype(np.int64).tobytes()).hexdigest()
            assert all(torch.equal(u, v) for u, v in zip(m.stats(), plain.stats()))
    for f in (0, 3, 9):
        a = Moves(tmp_path / "b", dev, 16, ext=tmp_path / "e", ext_pool=1, ext_holdout=f)
        b = Moves(tmp_path / "b", dev, 16, ext=tmp_path / "e", ext_pool=1, ext_holdout_split=f"k1f{f}")
        assert [list(g) for g in a.games] == [list(g) for g in b.games] and a.train == b.train


def test_moves_without_the_option_is_unchanged(tmp_path):
    """The default (empty) is the old path: same games, same meta, no new keys."""
    _moves_dir(tmp_path / "b")
    _test_extract_dir(tmp_path / "b", tmp_path / "e")
    dev = torch.device("cpu")
    for kw in ({}, {"ext_pool": 0}, {"ext_pool": 1, "ext_holdout": 4}):
        a = Moves(tmp_path / "b", dev, 16, ext=tmp_path / "e", **kw)
        b = Moves(tmp_path / "b", dev, 16, ext=tmp_path / "e", ext_holdout_split="", **kw)
        assert [list(g) for g in a.games] == [list(g) for g in b.games] and a.meta == b.meta
        assert not any(k.startswith(("holdout s", "holdout p")) for k in a.meta["ext"])


def test_moves_holdout_split_refusals(tmp_path):
    _moves_dir(tmp_path / "b")
    _test_extract_dir(tmp_path / "b", tmp_path / "e")
    _test_extract_dir(tmp_path / "b", tmp_path / "o", source="other")
    _test_extract_dir(tmp_path / "b", tmp_path / "n", games=9)
    dev = torch.device("cpu")
    for ext, kw in ((tmp_path / "e", {"ext_holdout": 0, "ext_holdout_split": "k2s0"}),
                    (tmp_path / "e", {"ext_holdout_split": "k2f0"}),
                    (tmp_path / "o", {"ext_holdout_split": "k2s0"}),
                    (tmp_path / "n", {"ext_holdout_split": "k2s0"}),
                    (None, {"ext_holdout_split": "k2s0"})):
        with pytest.raises(SystemExit):
            Moves(tmp_path / "b", dev, 16, ext=ext, **kw)


def test_train_holdout_split(tmp_path, monkeypatch):
    """train: --ext-holdout-split k1f1 trains bit for bit the --ext-holdout 1 weights; k2s0 with --ext-short
    repeats bit for bit and trains another head; the checkpoint's moves_meta records the split; both
    flags together stop."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    _moves_dir(tmp_path / "b")
    _test_extract_dir(tmp_path / "b", tmp_path / "e")
    base = ["--moves", str(tmp_path / "b"), "--allow-dirty", "--steps", "3", "--warmup", "1",
            "--save-steps", "3", "--players", "3", "--refs", "2", "--cap", "16", "--dim", "8",
            "--hidden", "16", "--host-moves", "--ext-moves", str(tmp_path / "e"), "--ext-pool", "1",
            "--ext-short"]

    def run(name, *extra):
        out = tmp_path / name
        assert train([*base, "--runs", str(out), "--name", name, *extra]) == 0
        (r,) = out.glob("*")
        return torch.load(r / "step3.pth", weights_only=False)

    def same(x, y):
        return all(torch.equal(x["state_dict"][k], y["state_dict"][k]) for k in x["state_dict"])

    old, new = run("f", "--ext-holdout", "1"), run("s", "--ext-holdout-split", "k1f1")
    assert same(old, new) and old["config"] == new["config"]
    assert old["moves_meta"]["ext"]["holdout"] == 1 and "holdout split" not in old["moves_meta"]["ext"]
    assert new["moves_meta"]["ext"]["holdout split"] == "k1f1"
    k2, k2b = run("k2", "--ext-holdout-split", "k2s0"), run("k2b", "--ext-holdout-split", "k2s0")
    assert same(k2, k2b) and not same(k2, new)
    assert k2["moves_meta"]["ext"]["holdout games"] == 2
    with pytest.raises(SystemExit):
        run("both", "--ext-holdout", "1", "--ext-holdout-split", "k2s0")
