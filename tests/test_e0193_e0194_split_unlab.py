"""`kg_head train` 的切身分與無標籤選項：同一人切成幾個身分；官方題目的棋當無標籤資料／偽標籤。

- 不給這些選項時每條路都和原本相同（這些選項都有自己的亂數流）；各臂跑得動、同設定兩次逐位相同；
- 切身分：同一人的 k 個位置拿不重疊的盤；`--split-fixed` 整次訓練都是同一種切法；`mask` 把兄弟從 softmax 拿掉，
  沒有兄弟時算式和 `exam_loss`＋`ge2e_loss` 相同；
- 無標籤：只取 `--ext-pool` 那一池的題目棋；`--unlab-held` 的是每個身分原本第 f 盤；`--ext-extra` 的偽標籤盤接在
  拿掉第 f 盤之後（考的那一盤永遠不在身分裡）；`--ext-extra-from` 到那一步才接上。
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from aicup_go.player.kg_head import (
    FEAT,
    WIDTH,
    Moves,
    fixed_parts,
    masked_exam_ge2e,
    split_draw,
    split_gids,
    train,
)
from aicup_go.player.style import exam_loss, ge2e_loss


def _base(d, players=5, games=16, length=12):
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


def _dir(base, d, group, source, pools, seed):
    mb = json.loads((base / "meta.json").read_text(encoding="utf-8"))
    d.mkdir()
    n = len(group)
    rng = np.random.default_rng(seed)
    np.save(d / "moves.npy", (rng.normal(size=(n * 12, FEAT)) + 5).astype(np.float16))
    np.save(d / "ply.npy", np.tile(np.arange(12) * 2, n).astype(np.int16))
    np.save(d / "offsets.npy", np.arange(0, n * 12 + 1, 12).astype(np.int64))
    np.save(d / "avg.npy", rng.normal(size=(n, 4 * WIDTH)).astype(np.float32))
    np.save(d / "group.npy", np.asarray(group, np.int64))
    meta = {"source": source, "players": int(max(group)) + 1, "val": 0, "games": n, "reader": mb["reader"],
            "pools": [{"candidates": k} for k in pools], "state": {}}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _official(tmp_path):
    """Base (4 training + 1 validation player, 16 games), candidates (pools of 2 and 3, 10 games each) and
    questions (pool 0: 2 questions of 2 and 3 games; pool 1: questions of 2 and 1 games)."""
    _base(tmp_path / "b")
    _dir(tmp_path / "b", tmp_path / "e", np.repeat(np.arange(5), 10), "aicup-test", [2, 3], 11)
    _dir(tmp_path / "b", tmp_path / "q", [0, 0, 1, 1, 1, 2, 2, 3], "aicup-test-questions", [2, 2], 12)
    return tmp_path / "b", tmp_path / "e", tmp_path / "q"


def test_moves_unlabelled_questions_and_pseudo_labels(tmp_path):
    b, e, q = _official(tmp_path)
    cpu = torch.device("cpu")
    plain = Moves(b, cpu, 16, ext=e, ext_pool=1, ext_holdout=3)
    m = Moves(b, cpu, 16, ext=e, ext_pool=1, ext_holdout=3, unlab=q)
    n0, first_q = 5, 5 * 16 + 5 * 10  # identities 5..7; the questions' first game after base and candidates
    assert m.train == plain.train and all(list(x) == list(y) for x, y in zip(m.games, plain.games))
    assert list(m.unlab) == [first_q + 5, first_q + 6, first_q + 7]  # pool 1's questions only (2 and 1 games)
    full = Moves(b, cpu, 16, ext=e)
    assert list(m.ext_held) == [int(full.games[n0 + 2 + j][3]) for j in range(3)]  # the original 4th game
    assert all(torch.equal(u, v) for u, v in zip(m.stats(), plain.stats()))
    labels = tmp_path / "pl.json"
    labels.write_text(json.dumps([{"pool": 1, "question index": 0, "candidate index": 2},
                                  {"pool": 0, "question index": 1, "candidate index": 0}]), encoding="utf-8")
    x = Moves(b, cpu, 16, ext=e, ext_pool=1, ext_holdout=3, unlab=q, ext_extra=labels)
    assert list(x.games[n0 + 2]) == list(plain.games[n0 + 2]) + [first_q + 5, first_q + 6]
    assert int(x.ext_held[2]) not in set(x.games[n0 + 2].tolist())  # the test game never joins
    assert [list(v) for v in x.extra_games[n0 + 2]] == [[first_q + 5, first_q + 6]]
    assert x.meta["ext"]["extra games"] == 2 and len(x.extra_games) == 1  # pool 0's row skipped
    _dir(b, tmp_path / "wrong", [0, 0], "aicup-test", [1], 13)  # a candidates dir is not a questions dir
    with pytest.raises(SystemExit):
        Moves(b, cpu, 16, ext=e, ext_pool=1, unlab=tmp_path / "wrong")
    with pytest.raises(SystemExit):  # unlabelled games go with --ext-moves
        Moves(b, cpu, 16, unlab=q)


def test_split_draw_gids_and_fixed_parts():
    games = [np.arange(i * 40, i * 40 + n) for i, n in enumerate([40, 30, 20, 12, 40])]
    rng = np.random.default_rng(0)
    for _ in range(10):
        owners, group = split_draw(rng, [0, 1, 2, 3, 4], games, 4, 0.5, 2, 15)
        assert len(owners) == 4 and owners[0] == owners[1] and owners[0] in (0, 1, 4)
        assert len(set(owners[2:])) == 2 and owners[0] not in owners[2:] and list(group) == owners
    parts = fixed_parts(games, [0, 1, 2, 3, 4], 2, 15, seed=0)
    assert sorted(parts) == [0, 1, 4] and parts.keys() == fixed_parts(games, range(5), 2, 15, 0).keys()
    for p, (a, c) in parts.items():
        assert not set(a) & set(c) and sorted([*a, *c]) == list(games[p]) and min(len(a), len(c)) >= 15
        again = fixed_parts(games, [0, 1, 2, 3, 4], 2, 15, seed=0)[p]
        assert list(again[0]) == list(a)

    class D:
        def __init__(self):
            self.games = games

        def batch(self, players, per, r):
            return np.concatenate([r.choice(self.games[p], per, replace=False) for p in players])

    g = split_gids(D(), [0, 0, 2], 2, 15, np.random.default_rng(1)).reshape(3, 15)
    assert not set(g[0]) & set(g[1]) and set(g[2]) <= set(games[2])
    g = split_gids(D(), [1, 1, 2], 2, 15, np.random.default_rng(1), parts).reshape(3, 15)
    assert set(g[0]) <= set(parts[1][0]) and set(g[1]) <= set(parts[1][1])


def test_masked_exam_ge2e_without_siblings_is_the_plain_sum():
    torch.manual_seed(0)
    e = torch.nn.functional.normalize(torch.randn(6, 9, 8), dim=-1)
    scale = torch.tensor(7.0)
    want = exam_loss(e, scale, 4)[0] + ge2e_loss(e, scale)[0]
    got, _ = masked_exam_ge2e(e, scale, 4, torch.zeros(6, 6, dtype=torch.bool))
    assert torch.allclose(got, want, atol=1e-6)
    block = torch.zeros(6, 6, dtype=torch.bool)
    block[0, 1] = block[1, 0] = True  # slots 0 and 1: one person
    got2, _ = masked_exam_ge2e(e, scale, 4, block)
    assert torch.isfinite(got2) and got2 < want  # a negative less in every softmax of the pair


def test_train_split_and_unlabelled_arms(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    b, e, q = _official(tmp_path)
    base = ["--moves", str(b), "--allow-dirty", "--steps", "4", "--warmup", "1", "--save-steps", "4",
            "--players", "3", "--refs", "2", "--cap", "16", "--dim", "8", "--hidden", "16", "--host-moves",
            "--mixup", "0.4"]

    def run(name, *extra):
        out = tmp_path / name
        assert train([*base, "--runs", str(out), "--name", name, *extra]) == 0
        (r,) = out.glob("*")
        return torch.load(r / "step4.pth", weights_only=False)["state_dict"]

    def same(x, y):
        return all(torch.equal(x[k], y[k]) for k in x)

    plain = run("plain")
    arms = {"neg": ["--split-frac", "0.67"], "mask": ["--split-frac", "0.67", "--split-mode", "mask"],
            "fixed": ["--split-frac", "0.67", "--split-fixed"],
            "merge": ["--split-frac", "0.67", "--split-until", "2", "--rewarm-at", "2", "--rewarm-peak", "0.5"]}
    for name, extra in arms.items():
        x, y = run(name, *extra), run(name + "2", *extra)
        assert same(x, y) and not same(x, plain), name
    with pytest.raises(SystemExit):
        run("bad", "--split-fixed")  # needs --split-frac
    ext = ["--ext-moves", str(e), "--ext-pool", "1", "--ext-holdout", "3"]
    e25 = run("e25", *ext)
    labels = tmp_path / "pl.json"
    labels.write_text(json.dumps([{"pool": 1, "question index": 0, "candidate index": 2}]), encoding="utf-8")
    unl = ["--unlab-moves", str(q)]
    ent = ["--unlab-held", "--ent-weight", "0.1", "--ent-every", "2", "--ent-batch", "4"]
    for name, extra in {"qpl": [*unl, "--ext-extra", str(labels)], "ent": [*unl, *ent],
                        "qplent": [*unl, "--ext-extra", str(labels), *ent],
                        "staged": [*unl, "--ext-extra", str(labels), "--ext-extra-from", "2", *ent,
                                   "--ent-from", "1"]}.items():
        x, y = run(name, *ext, *extra), run(name + "2", *ext, *extra)
        assert same(x, y) and not same(x, e25), name
    with pytest.raises(SystemExit):
        run("bad2", *ext, *unl)  # unlabelled games without a use
    with pytest.raises(SystemExit):
        run("bad3", *ext, *unl, "--ext-extra", str(labels), "--ext-extra-from", "9")
