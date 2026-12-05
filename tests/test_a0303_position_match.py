"""參考局面比對（analysis/A0303_position_match.py）：留一盤的切法不會讓題目那盤出現在任何人的參考裡；局面完全相同、
偏離也相同時分數最大；對調題目與參考時「候選整體平均」那一臂對稱，關掉找相似局面就退回它；隨機對照只用那位候選的參考；
植入「跟局面有關」的習慣時，局面比對認得出主人、整體平均認不出；偏離與一致程度的度量和 tilt 成員的一階統計量一致。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("a0303", ROOT / "analysis" / "A0303_position_match.py")
a0303 = importlib.util.module_from_spec(spec)
sys.modules["a0303"] = a0303
spec.loader.exec_module(a0303)  # 也把 analysis/ 放進 sys.path，下面的匯入才找得到
from A0259_official_check import (
    query_positions,
    ranks_of,
    split_names,
)


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def test_split_layout_never_puts_a_question_game_in_any_reference():
    rng = np.random.default_rng(0)
    n = 600
    lens = rng.integers(0, 6, n * 10)  # 有些盤沒有自己的手
    off = np.concatenate([[0], np.cumsum(lens)])
    owner_of_move = np.repeat(np.arange(n * 10) // 10, lens)
    for s in split_names(list(range(10)), [1, 2, 3, 5], 3):
        q = query_positions(s, n)
        k = q.shape[1]
        qm, rm, rg = a0303.split_layout(n, q, off)
        q_all, r_all = np.concatenate(qm), np.concatenate(rm)
        assert np.intersect1d(q_all, r_all).size == 0  # 題目盤不在任何人的參考裡
        assert np.array_equal(np.sort(np.concatenate([q_all, r_all])), np.arange(off[-1]))
        for i in (0, 1, 299, 599):
            assert np.all(owner_of_move[qm[i]] == i) and np.all(owner_of_move[rm[i]] == i)
            ref_games = i * 10 + np.flatnonzero(~np.isin(np.arange(10), q[i]))
            assert len(ref_games) == 10 - k  # 參考＝其餘 10 − k 盤
            assert np.array_equal(rg[i], np.repeat(ref_games, lens[ref_games]))


def test_identical_positions_and_deviations_score_highest():
    rng = np.random.default_rng(1)
    D, m = 12, 6
    eq = unit(rng.normal(size=(m, D))).astype(np.float32)
    dq = (3 * unit(rng.normal(size=(m, D)))).astype(np.float32)  # 每手偏離的長度都一樣
    others_e = unit(rng.normal(size=(20, D))).astype(np.float32)
    others_d = (3 * unit(rng.normal(size=(20, D)))).astype(np.float32)
    cands = {
        "same position, same deviation": (np.vstack([eq, others_e]), np.vstack([dq, others_d])),
        "same position, other deviation": (np.vstack([eq, others_e]),
                                           np.vstack([(3 * unit(rng.normal(size=(m, D)))).astype(np.float32),
                                                      others_d])),
        "random": (unit(rng.normal(size=(26, D))).astype(np.float32),
                   (3 * unit(rng.normal(size=(26, D)))).astype(np.float32)),
    }
    got = {}
    for name, (er, dr) in cands.items():
        sc, dg = a0303.move_scores(dq, eq, dr, er, np.arange(len(dr)), (1, 4), np.random.default_rng(0))
        got[name] = sc["pm_k1"]
        if name == "same position, same deviation":
            assert abs(dg["cos 1st"] / m - 1.0) < 1e-5  # 最像的就是同一個局面
            assert np.allclose(sc["pm_k1"], (dq.astype(np.float64) ** 2).sum(axis=1), rtol=1e-5)  # 柯西不等式的上界
    best = got["same position, same deviation"]
    assert np.all(best >= got["same position, other deviation"] - 1e-6)
    assert np.all(best >= got["random"] - 1e-6)
    assert best.sum() > max(got["same position, other deviation"].sum(), got["random"].sum())


def test_swap_symmetry_and_nested_reduction():
    rng = np.random.default_rng(2)
    D = 10
    q_e, q_d = unit(rng.normal(size=(7, D))).astype(np.float32), rng.normal(size=(7, D)).astype(np.float32)
    r_e, r_d = unit(rng.normal(size=(15, D))).astype(np.float32), rng.normal(size=(15, D)).astype(np.float32)
    ks = (4, 64)
    a, _ = a0303.move_scores(q_d, q_e, r_d, r_e, np.arange(15), ks, np.random.default_rng(0))
    b, _ = a0303.move_scores(r_d, r_e, q_d, q_e, np.arange(7), ks, np.random.default_rng(0))
    assert abs(a["glob"].mean() - b["glob"].mean()) < 1e-6  # 平均一致程度：題目、參考對調不變
    # 全部局面一樣（餘弦都 1、權重均等）且 K ≥ 參考手數：局面比對＝隨機（同一組手）＝整體平均
    same = np.tile(unit(rng.normal(size=(1, D))), (15, 1)).astype(np.float32)
    c, _ = a0303.move_scores(q_d, same[:7], r_d, same, np.arange(15), ks, np.random.default_rng(0))
    assert np.allclose(c["pm_k64"], c["glob"], atol=1e-5)
    assert np.allclose(c["rnd_k64"], c["glob"], atol=1e-5)


def test_random_control_uses_that_candidate_only():
    rng = np.random.default_rng(3)
    D = 8
    v = rng.normal(size=D).astype(np.float32)
    dq, eq = rng.normal(size=(9, D)).astype(np.float32), unit(rng.normal(size=(9, D))).astype(np.float32)
    dr, er = np.tile(v, (30, 1)), unit(rng.normal(size=(30, D))).astype(np.float32)
    sc, _ = a0303.move_scores(dq, eq, dr, er, np.arange(30) // 10, (2, 8), np.random.default_rng(5))
    want = dq.astype(np.float64) @ v.astype(np.float64)
    for arm in ("pm_k2", "pm_k8", "rnd_k2", "rnd_k8", "glob"):
        assert np.allclose(sc[arm], want, rtol=1e-5, atol=1e-5)


def test_restricted_matrix_only_reorders_the_top():
    from aicup_go.player.fusion import zscore_rows

    rng = np.random.default_rng(4)
    n, T = 30, 10
    top = np.stack([rng.choice(n, T, replace=False) for _ in range(n)])
    S = rng.normal(size=(n, T))
    M = a0303.restricted(S, top)
    assert np.allclose(np.take_along_axis(M, top, axis=1), S.astype(np.float32))
    mask = np.ones((n, n), bool)
    mask[np.arange(n)[:, None], top] = False
    assert np.allclose(M[mask].reshape(n, -1), S.min(axis=1, keepdims=True).astype(np.float32))
    Z = zscore_rows(M)
    zt = np.take_along_axis(Z, top, axis=1)
    assert np.array_equal(np.argsort(-zt, axis=1, kind="stable"), np.argsort(-S, axis=1, kind="stable"))
    assert np.all(Z[mask].reshape(n, -1) <= zt.min(axis=1, keepdims=True) + 1e-9)


def test_planted_position_dependent_style_is_found_and_average_misses_it():
    rng = np.random.default_rng(5)
    n, moves, D = 20, 16, 32
    centres = unit(rng.normal(size=(2, D)))
    style = unit(rng.normal(size=(n, D)))  # 第 0 種局面偏向 +u、第 1 種偏向 −u：整體平均約 0
    G = n * 10
    tau = rng.integers(0, 2, (G, moves))
    owner = np.repeat(np.arange(G) // 10, moves)
    t = tau.reshape(-1)
    desc = unit(centres[t] + 0.05 * rng.normal(size=(G * moves, D))).astype(np.float32)
    dev = (np.where(t[:, None] == 0, 1.0, -1.0) * style[owner] + 0.3 * rng.normal(size=(G * moves, D)))
    dev = dev.astype(np.float32)
    off = np.arange(G + 1) * moves
    q = query_positions("k1f3", n)
    qm, rm, rg = a0303.split_layout(n, q, off)
    top = np.tile(np.arange(n), (n, 1))  # 全部候選都排
    ks = (4, 32)
    S1, diag = a0303.split_scores(desc, dev, qm, rm, rg, top, ks, [0, 0, 0])
    S2, _ = a0303.split_scores(desc, dev, qm, rm, rg, top, ks, [0, 0, 0])
    assert all(np.array_equal(S1[k], S2[k]) for k in S1)  # 種子固定：重算逐位相同
    acc = {k: float(np.mean(ranks_of(a0303.restricted(v, top), np.arange(n)) == 1)) for k, v in S1.items()}
    assert acc["pm_k4"] >= 0.9, acc
    assert acc["pm_k4"] >= acc["glob"] + 0.4, acc
    assert acc["pm_k4"] >= acc["rnd_k4"] + 0.4, acc
    assert diag["cos 1st"] > 0.8 and diag["distinct games k4"] >= 1


def test_deviation_and_metric_match_the_tilt_statistics():
    rng = np.random.default_rng(6)
    m, D = 40, 6
    sx = rng.normal(size=(m, 17, D)).astype(np.float16)
    sl = np.log(rng.dirichlet(np.ones(17), size=m)).astype(np.float32)
    so = np.ones((m, 17), bool)
    so[: m // 2, 16] = False  # 前一半：實下點在前 16 名內（第 17 格無效）
    sa = np.where(np.arange(m) < m // 2, rng.integers(0, 16, m), 16)
    mu, sd = np.zeros(D, np.float32), np.ones(D, np.float32)
    desc, dev, fisher, valid = a0303.move_arrays(sx, sl, so, sa, mu, sd, chunk=7)
    X = sx.astype(np.float64)
    p = np.where(so, np.exp(sl), 0.0)
    p /= p.sum(axis=1, keepdims=True)
    e = np.einsum("ms,msd->md", p, X)
    assert valid.all()
    assert np.allclose(dev, X[np.arange(m), sa] - e, atol=1e-4)  # tilt 成員在 u＝0 的梯度
    p16 = np.exp(sl[:, :16]) / np.exp(sl[:, :16]).sum(axis=1, keepdims=True)
    assert np.allclose(desc, np.einsum("ms,msd->md", p16, X[:, :16]), atol=1e-4)  # 不看第 17 格（實下點）
    F = sum((p[i][:, None] * (X[i] - e[i])).T @ (X[i] - e[i]) for i in range(m))
    assert np.allclose(fisher, F, atol=1e-3)
    raw = dev.astype(np.float64).copy()
    a0303.finish_arrays(desc, dev, fisher, valid, lam=0.3, metric="mahal")
    c = raw - raw.mean(axis=0)
    Minv = np.linalg.inv(F / m + 0.3 * np.eye(D))
    assert np.allclose(dev.astype(np.float64) @ dev.astype(np.float64).T, c @ Minv @ c.T, atol=1e-3)
    assert np.allclose(np.linalg.norm(desc, axis=1), 1.0, atol=1e-5)
