"""「最像的一盤」（maxsim）成員（analysis/A0325_player_maxsim.py）：三種讀法（maxsim／cen／top3）和逐一計算的結果相同；
每個頭先 z 分數再平均；真題矩陣的格式（候選排序、題目照檔案順序）、逐位比、快取的 SHA-256 不對就停。全部是合成資料。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("a0325", ROOT / "analysis" / "A0325_player_maxsim.py")
a0325 = importlib.util.module_from_spec(spec)
sys.modules["a0325"] = a0325
spec.loader.exec_module(a0325)  # 也把 analysis/ 放進 sys.path，下面的匯入才找得到

from aicup_go.player.fusion import zscore_rows
from aicup_go.player.kg_lr import job_key
from aicup_go.submit.formats import CandidateGame, Question, write_candidates, write_questions

TAGS = (("pub", "public"), ("priv", "private"))


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def brute(qv, sizes, rv, arm):
    out = np.zeros((len(sizes), rv.shape[0]))
    pos = 0
    for i, k in enumerate(sizes):
        for c in range(rv.shape[0]):
            vals = []
            for g in qv[pos:pos + k]:
                cos = np.array([g @ r for r in rv[c]])
                if arm == "maxsim":
                    vals.append(cos.max())
                elif arm == "top3":
                    vals.append(np.sort(cos)[-3:].mean())
                else:
                    cen = rv[c].mean(axis=0)
                    vals.append(g @ (cen / np.linalg.norm(cen)))
            out[i, c] = np.mean(vals)
        pos += k
    return out


def test_arm_scores_match_a_brute_force_loop():
    rng = np.random.default_rng(0)
    sizes = [1, 3, 2, 5, 1]
    qv = unit(rng.normal(size=(sum(sizes), 16)))
    rv = unit(rng.normal(size=(7, 6, 16)))
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    for arm in a0325.ARMS:
        assert np.allclose(a0325.arm_scores(qv, starts, rv, arm), brute(qv, sizes, rv, arm), atol=1e-12)
    with pytest.raises(SystemExit):
        a0325.arm_scores(qv, starts, rv, "mean")


def test_member_z_scores_each_head_then_averages():
    rng = np.random.default_rng(1)
    sizes = [2, 1, 1, 5]
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    qvs = [unit(rng.normal(size=(sum(sizes), 8))) for _ in range(3)]
    rvs = [unit(rng.normal(size=(5, 4, 8))) for _ in range(3)]
    mat, raw = a0325.member(qvs, starts, rvs, "maxsim")
    want = sum(zscore_rows(a0325.arm_scores(q, starts, r, "maxsim")) for q, r in zip(qvs, rvs)) / 3
    assert np.allclose(mat, want, atol=1e-12) and len(raw) == 3
    assert np.allclose(mat.mean(axis=1), 0, atol=1e-12)  # 每題在候選之間 z 分數後平均，列平均是 0


def tiny(d: Path, vec, n: int = 12, nq: int = 8, seed: int = 0, heads: int = 2) -> Path:
    """canon 格式的小考卷（每池 n 位候選各 10 盤、nq 題 1／2／3／5 盤，題號與檔案順序都不是排序的）＋假的 kg_head
    cache（``heads`` 個頭）。``vec(h, pool, owner, i)`` 給第 h 個頭的向量（i：該池第幾盤，候選盤在前）。"""
    rng = np.random.default_rng(seed)
    d.mkdir(parents=True)
    keys, rows = [], []
    for p, tag in TAGS:
        games, qs, i = [], [], 0
        for c in range(n):
            for g in range(10):
                sgf, colour = f"(;SZ[19]C[{p}-{c}-{g}])", "BW"[(c + g) % 2]
                games.append(CandidateGame(f"{p}_g_v2-{c:03d}{g}", f"{p}_p_v2-{c:03d}", sgf, colour))
                keys.append(job_key(sgf, colour))
                rows.append([vec(h, p, c, i) for h in range(heads)])
                i += 1
        rng.shuffle(games)  # 檔案順序不是候選順序
        for qn in range(nq):
            owner, k = int(rng.integers(n)), (1, 2, 3, 5)[qn % 4]
            sgfs = tuple(f"(;SZ[19]C[{p}-q{qn}-{j}])" for j in range(k))
            cols = tuple("BW"[j % 2] for j in range(k))
            for s, c in zip(sgfs, cols):
                keys.append(job_key(s, c))
                rows.append([vec(h, p, owner, i) for h in range(heads)])
                i += 1
            qs.append(Question(f"{p}_q_v2-{nq - qn:04d}", sgfs, cols))
        write_candidates(d / f"player_identification_candidates_{tag}.csv", games)
        write_questions(d / f"player_identification_test_{tag}.csv", qs)
    cache = d / "features.npz"
    np.savez(cache, keys=np.array(keys), head_names=np.array(["head", "head2", "head3"][:heads]),
             head_sha256=np.array([c * 64 for c in "abc"[:heads]]),
             **{f"head_{h}": np.stack([r[h] for r in rows]) for h in range(heads)})
    return cache


def planted(dim: int = 32, noise: float = 0.2, seed: int = 0):
    rng = np.random.default_rng(seed)
    centre = {p: unit(rng.normal(size=(12, dim))) for p, _ in TAGS}
    return lambda h, p, owner, i: unit(centre[p][owner] + noise * rng.normal(size=dim))


def test_test_matrix_format_compare_and_cache_sha(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    cache = tiny(tmp_path / "t", planted(seed=3))
    base = ["test-matrix", "--cache", str(cache), "--cache-sha", "any", "--canon", str(tmp_path / "t")]
    assert a0325.main([*base, "--out", str(tmp_path / "o1")]) == 0
    z = np.load(tmp_path / "o1" / "maxsim_test.npz")
    from aicup_go.submit.formats import read_questions

    for p, tag in TAGS:
        assert list(z[f"{p}__cands"]) == [f"{p}_p_v2-{c:03d}" for c in range(12)]  # 候選照編號排序
        qs = read_questions(tmp_path / "t" / f"player_identification_test_{tag}.csv")
        assert list(z[f"{p}__qids"]) == [q.question_id for q in qs]  # 題目照檔案順序
        assert z[f"{p}__scores"].shape == (8, 12) and z[f"{p}__scores"].dtype == np.float64
    assert a0325.main([*base, "--compare", str(tmp_path / "o1"), "--out", str(tmp_path / "o2")]) == 0
    with np.load(cache) as c:  # 改一點點向量 → 逐位比不同 → 回 4
        arr = {k: c[k] for k in c.files}
    arr["head_0"] = arr["head_0"] + 1e-6
    bad = tmp_path / "bad.npz"
    np.savez(bad, **arr)
    assert a0325.main(["test-matrix", "--cache", str(bad), "--cache-sha", "any", "--canon", str(tmp_path / "t"),
                       "--compare", str(tmp_path / "o1"), "--out", str(tmp_path / "o3")]) == 4
    with pytest.raises(SystemExit):  # 不是上傳清單記的那份快取 → 停
        a0325.main(["test-matrix", "--cache", str(cache), "--canon", str(tmp_path / "t"), "--out", str(tmp_path / "o4")])
