"""參考局面比對・訓練版（analysis/A0304_position_match_trained.py）：假題的題目盤（含同一份 SGF）不會進任何人的參考、
難負例來自代理分數前幾名；模型在「溫度極大、不設上限、不扣平均、不加熟悉度、修正為 0」時就是不訓練版的 pm_k1；同一盤的
總票數上限有作用；候選順序打亂時分數跟著打亂；隨機局面對照只換局面、不換偏離；合成資料上訓練逐位可重現，而且學得到
「壓低和身分無關的雜訊」。"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("a0304", ROOT / "analysis" / "A0304_position_match_trained.py")
a0304 = importlib.util.module_from_spec(spec)
sys.modules["a0304"] = a0304
spec.loader.exec_module(a0304)  # 也把 analysis/ 放進 sys.path
import A0303_position_match as a0303


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def toy_store(n_players: int = 30, games: int = 12, seed: int = 0):
    rng = np.random.default_rng(seed)
    games_of = [np.arange(p * games, (p + 1) * games) for p in range(n_players)]
    glen = rng.integers(0, 4, n_players * games)
    glen[::5] = 3  # 每人至少幾盤有自己的手
    sgf = np.arange(n_players * games)
    vbar = rng.normal(size=(n_players, 8))
    return rng, games_of, glen, sgf, vbar


def test_episode_never_puts_a_query_game_or_its_sgf_in_any_reference():
    rng, games_of, glen, sgf, vbar = toy_store()
    sgf[5 * 12 + 3] = sgf[0 * 12 + 0]  # 第 5 位的一盤和第 0 位的第 0 盤是同一份棋譜（兩方各一）
    pool = np.arange(len(games_of))

    def qsum_of(q):
        return np.ones(8) * len(q)

    n_drop = 0
    for k in (1, 2, 3, 5):
        for trial in range(40):
            anchor = int(rng.integers(0, len(pool))) if trial else 0
            ep = a0304.make_episode(rng, anchor, pool, games_of, glen, sgf, vbar, qsum_of, k, hard=5, hard_pool=8)
            if ep is None:
                continue
            q = ep["q"]
            assert len(q) == k and np.all(glen[q] > 0) and np.all(np.isin(q, games_of[anchor]))
            cands = list(ep["cands"])
            assert len(cands) == len(set(cands)) == 10 and cands[ep["label"]] == anchor
            for c, r in zip(ep["cands"], ep["refs"], strict=True):
                assert np.intersect1d(r, q).size == 0  # 題目盤不在任何人的參考
                assert not np.isin(sgf[r], sgf[q]).any()  # 同一份棋譜也不在
                assert np.all(np.isin(r, games_of[c]))  # 每人只用自己的盤
                assert len(r) <= 10 - k
                if c == anchor:
                    assert len(r) == min(10 - k, 12 - k)
            others = pool[pool != anchor]
            proxy = vbar[others] @ qsum_of(q)
            top = others[np.lexsort((others, -proxy))][:8]
            assert len(ep["hard"]) == 5 and np.all(np.isin(ep["hard"], top))  # 難負例來自代理分數前 8 名
            n_drop += ep["same sgf dropped"]
    assert n_drop > 0  # 同一份棋譜的那盤真的被拿掉過


def sharp_model(cap: float = 1.0) -> a0304.PosMatch:
    m = a0304.PosMatch(rank=4, s0=1e4, cap=cap)
    with torch.no_grad():
        m.gate_b.fill_(50.0)  # λ＝1：只用局部
    return m


def toy_pack(rng, C=3, Q=7, R=25, Dm=a0304.D, games=5):
    desc = unit(rng.normal(size=(Q + C * R, Dm))).astype(np.float32)
    dev = rng.normal(size=(Q + C * R, Dm)).astype(np.float32)
    valid = np.ones(len(desc), bool)
    phase = rng.integers(0, 3, len(desc)).astype(np.int8)
    qm = np.arange(Q)
    refs = [Q + c * R + np.arange(R) for c in range(C)]
    rg = [np.sort(rng.integers(0, games, R)) for _ in range(C)]
    return desc, dev, valid, phase, qm, refs, rg


def test_sharp_model_equals_e0159_nearest_neighbour():
    rng = np.random.default_rng(1)
    desc, dev, valid, phase, qm, refs, rg = toy_pack(rng)
    # 每位候選的參考裡，每一手題目都有一個明顯最像的局面（不會兩手幾乎同分，溫度極大時注意力只落在它上面）
    for r in refs:
        desc[r[:len(qm)]] = unit(desc[qm] + 0.3 * rng.normal(size=desc[qm].shape)).astype(np.float32)
    m = sharp_model()
    with torch.no_grad():
        per = m.per_move(a0304.pack(desc, dev, valid, phase, qm, refs, rg)).double().numpy()
    w = torch.nn.functional.softplus(m.w_phase).detach().numpy()[phase[qm]]
    for c, r in enumerate(refs):
        sc, _ = a0303.move_scores(dev[qm], desc[qm], dev[r], desc[r], rg[c], (1,), np.random.default_rng(0))
        assert np.allclose(per[c] / w, sc["pm_k1"], rtol=1e-3, atol=1e-3)


def test_overall_average_matches_e0159_glob_even_with_padding():
    rng = np.random.default_rng(6)
    desc, dev, valid, phase, qm, refs, rg = toy_pack(rng, C=3, R=25)
    refs = [refs[0][:9], refs[1], refs[2][:3]]  # 參考手數不同 → 補齊的位置不能算進「整體平均」
    rg = [rg[0][:9], rg[1], rg[2][:3]]
    m = a0304.PosMatch(rank=4)
    with torch.no_grad():
        m.gate_b.fill_(-50.0)  # λ＝0：只用整體平均
        per = m.per_move(a0304.pack(desc, dev, valid, phase, qm, refs, rg)).double().numpy()
    w = torch.nn.functional.softplus(m.w_phase).detach().numpy()[phase[qm]]
    for c, r in enumerate(refs):
        sc, _ = a0303.move_scores(dev[qm], desc[qm], dev[r], desc[r], rg[c], (1,), np.random.default_rng(0))
        assert np.allclose(per[c] / w, sc["glob"], rtol=1e-4, atol=1e-4)


def test_cap_limits_the_votes_of_one_game():
    rng = np.random.default_rng(2)
    Q, R = 4, 10
    q_desc = unit(rng.normal(size=(Q, a0304.D))).astype(np.float32)
    v = rng.normal(size=a0304.D).astype(np.float32)
    desc = np.concatenate([q_desc, np.repeat(q_desc[:1], 5, axis=0), unit(rng.normal(size=(5, a0304.D)))]).astype(np.float32)
    desc[Q:Q + 5] = q_desc[:1]  # 第 0 盤：五手都和題目第 0 手同一個局面
    dev = np.concatenate([rng.normal(size=(Q, a0304.D)), np.tile(v, (5, 1)), np.zeros((5, a0304.D))]).astype(np.float32)
    valid = np.ones(len(desc), bool)
    phase = np.ones(len(desc), np.int8)
    qm = np.arange(Q)
    refs = [Q + np.arange(R)]
    rg = [np.array([0] * 5 + [1] * 5)]
    b = a0304.pack(desc, dev, valid, phase, qm, refs, rg)
    with torch.no_grad():
        free = sharp_model(cap=1.0).per_move(b)[0, 0].item()
        capped = sharp_model(cap=0.5).per_move(b)[0, 0].item()
    want = float(dev[0].astype(np.float64) @ v.astype(np.float64))
    assert math.isclose(free, want, rel_tol=1e-3, abs_tol=1e-3)
    assert math.isclose(capped, 0.5 * want, rel_tol=1e-3, abs_tol=1e-3)  # 一盤最多拿 κ＝0.5 的票


def test_candidate_order_does_not_matter_and_random_control_only_moves_positions():
    rng = np.random.default_rng(3)
    desc, dev, valid, phase, qm, refs, rg = toy_pack(rng, C=4)
    m = a0304.PosMatch(rank=4)
    with torch.no_grad():
        m.beta.fill_(0.7)
        m.phi.fill_(0.3)
        m.Ua.normal_()
        m.Ub.normal_()
        perms = [rng.permutation(len(r)) for r in refs]
        b = a0304.pack(desc, dev, valid, phase, qm, refs, rg, perms)
        S = m.total(m.per_move(b)).numpy()
        order = [2, 0, 3, 1]
        b2 = a0304.pack(desc, dev, valid, phase, qm, [refs[i] for i in order], [rg[i] for i in order],
                        [perms[i] for i in order])
        S2 = m.total(m.per_move(b2)).numpy()
        assert np.allclose(S2, S[order], rtol=1e-5, atol=1e-5)  # 扣掉的組平均對候選順序不變
        # 每位候選的參考手偏離都一樣、不設每盤上限時，打亂局面不改分數（只換「比哪幾手」，不換偏離；
        # 有上限時，打亂會改變注意力落在哪幾盤、被壓掉多少，分數就不同）
        m.cap = 1.0
        dev2 = dev.copy()
        for r in refs:
            dev2[r] = dev2[r[0]]
        b3 = a0304.pack(desc, dev2, valid, phase, qm, refs, rg, perms)
        assert np.allclose(m.per_move(b3).numpy(), m.per_move(b3, permuted=True).numpy(), rtol=1e-4, atol=1e-4)


@pytest.fixture
def train_env(monkeypatch):
    """train 會把全域設成確定性演算法、改 torch 與 BLAS 的執行緒數：測完還原，免得影響其他測試。"""
    from threadpoolctl import threadpool_limits

    monkeypatch.setenv("PYTHONHASHSEED", "0")
    threads = torch.get_num_threads()
    with threadpool_limits(limits=None):  # 離開時還原 BLAS 原本的執行緒數
        yield
    torch.use_deterministic_algorithms(False)
    torch.set_num_threads(threads)


def synth(tmp_path, players: int, val: int, moves: int) -> Path:
    data = tmp_path / "synth"
    assert a0304.main(["synth-train", "--out", str(data), "--players", str(players), "--val", str(val), "--games", "12",
                       "--moves", str(moves), "--plant", "1.5", "--nuisance", "8.0", "--chunk-players", "50"]) == 0
    return data


def train(data: Path, out: Path, players: int, val: int, steps: int) -> dict:
    import json

    assert a0304.main(["train", "--data", str(data), "--players", str(players), "--val", str(val), "--batch", "16",
                       "--threads", "2", "--calib", "8", "--lr", "1e-2", "--steps", str(steps), "--val-every", str(steps),
                       "--log-every", str(steps), "--out", str(out)]) == 0
    return json.loads((out / "train.json").read_text(encoding="utf-8"))


def test_training_is_reproducible(tmp_path, train_env):
    data = synth(tmp_path, 40, 12, 8)
    r1 = train(data, tmp_path / "r1", 40, 12, 6)
    r2 = train(data, tmp_path / "r2", 40, 12, 6)
    assert r1["weights sha256"] == r2["weights sha256"]  # 同一台、同樣執行緒數：逐位相同
    assert r1["val"]["6"] == r2["val"]["6"]


@pytest.mark.slow
def test_training_learns_to_drop_identity_free_noise(tmp_path, train_env):
    data = synth(tmp_path, 200, 40, 12)
    info = train(data, tmp_path / "long", 200, 40, 100)
    assert info["val"]["100"]["top1"] > info["val"]["0"]["top1"] + 0.02  # 在沒看過的棋手上變好
    m, _ = a0304.load_model(str(tmp_path / "long" / "model.pt"), "cpu")
    d = np.diag(np.eye(a0304.D) + (m.Ub @ m.Vb.T).detach().numpy())
    assert d[:32].mean() < d[32:].mean() - 0.1  # 和身分無關的雜訊維度被壓低
