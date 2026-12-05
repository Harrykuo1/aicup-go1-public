"""小成員合包（analysis/A0311_player_bundle.py）：真題版的計分函式在方陣上和留一盤的 `split_scores`／`split_official`
逐位相同，白化統計只用候選盤；手順雜湊不看 SGF 的其他欄位；同一份棋譜的題目盤不進那位候選的參考；`tops_from_variant`
的 s-norm 重算要和 variant 的 final 相同。"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("a0311", ROOT / "analysis" / "A0311_player_bundle.py")
a0311 = importlib.util.module_from_spec(spec)
sys.modules["a0311"] = a0311
spec.loader.exec_module(a0311)  # 也把 analysis/、src/ 放進 sys.path
import A0303_position_match as a03

from aicup_go.player.assign import snorm_scores


def members_of(synth: dict) -> list[dict]:
    out = []
    for x in synth["members"]:
        name, _, rest = x.partition("=")
        r, pub, priv = rest.split(":", 2)
        out.append({"name": name, "r": float(r), "loo": {"pub": pub, "priv": priv}})
    return out


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    td = tmp_path_factory.mktemp("planted")
    return td, a0311.synth_files(td, n=120, plant=0.8, seed=11)


# ---- 真題版的計分 -------------------------------------------------------------------------------------

def square_case(n: int = 24, seed: int = 0):
    rng = np.random.default_rng(seed)
    lens = rng.integers(0, 7, n * 10)
    off = np.concatenate([[0], np.cumsum(lens)])
    m = int(off[-1])
    desc = rng.normal(size=(m, 384)).astype(np.float32)
    desc /= np.linalg.norm(desc, axis=1, keepdims=True)
    dev = rng.normal(size=(m, 384)).astype(np.float32)
    q = np.stack([rng.permutation(10)[:2] for _ in range(n)])
    qm, rm, rg = a03.split_layout(n, q, off)
    top = a03.top_from_matrix(rng.normal(size=(n, n)), 6)
    return desc, dev, qm, rm, rg, top, rng


def test_pair_scores_equals_split_scores_on_a_square_layout():
    desc, dev, qm, rm, rg, top, _ = square_case()
    want, _ = a03.split_scores(desc, dev, qm, rm, rg, top, (4, 32), [7, 1, 2])
    got = a0311.pair_scores(desc, dev, qm, rm, rg, top, (4, 32), [7, 1, 2], len(top))
    for arm in ("pm_k4", "pm_k32", "rnd_k4", "glob"):
        assert np.array_equal(got[arm], want[arm])


def test_pmt_scores_equals_split_official_on_a_square_layout():
    import A0304_position_match_trained as a04
    import torch

    desc, dev, qm, rm, rg, top, rng = square_case(n=16, seed=1)
    valid = rng.random(len(desc)) > 0.05
    phase = a04.phase_of(rng.integers(0, 250, len(desc)))
    torch.manual_seed(0)
    model = a04.PosMatch()
    with torch.no_grad():
        model.log_scale.fill_(0.3)
        model.phi.fill_(0.2)
        model.beta.fill_(0.5)
    want = a04.split_official(model, desc, dev, valid, phase, qm, rm, rg, top, [1, 2, 3], torch.device("cpu"))
    got = a0311.pmt_scores(model, desc, dev, valid, phase, qm, rm, rg, top, torch.device("cpu"))
    assert np.array_equal(got, want["pmt"])


def test_whitening_from_candidates_matches_finish_arrays():
    rng = np.random.default_rng(4)
    n = 300
    desc = rng.normal(size=(n, 384)).astype(np.float32)
    dev = rng.normal(size=(n, 384)).astype(np.float32)
    Y = rng.normal(size=(2 * n, 384))
    fisher = Y.T @ Y
    valid = rng.random(n) > 0.1
    d1, v1 = desc.copy(), dev.copy()
    a03.finish_arrays(d1, v1, fisher, valid)
    st = a0311.whiten_stats(desc, dev, fisher, valid)
    d2, v2 = desc.copy(), dev.copy()
    a0311.whiten_apply(d2, v2, valid, st)
    assert np.array_equal(d1, d2) and np.array_equal(v1, v2)


def test_restricted_rect():
    rng = np.random.default_rng(5)
    S = rng.normal(size=(7, 3))
    top = np.stack([rng.permutation(7)[:3] for _ in range(7)])
    assert np.array_equal(a0311.restricted_rect(S, top, 7), a03.restricted(S, top))
    M = a0311.restricted_rect(S[:4], top[:4], 11)
    assert M.shape == (4, 11) and M.dtype == np.float32
    for i in range(4):
        rest = np.setdiff1d(np.arange(11), top[i])
        assert np.all(M[i, rest] == np.float32(S[i].min()))
        assert np.array_equal(M[i, top[i]], S[i].astype(np.float32))


def test_moves_hash_ignores_headers_and_concat_games():
    a = "(;GM[1]SZ[19]PB[x];B[pd];W[dd];B[pp])"
    b = "(;GM[1]SZ[19]PB[y]HD[0];B[pd];W[dd];B[pp])"
    c = "(;GM[1]SZ[19];B[pd];W[dp];B[pp])"
    assert a0311.moves_hash(a) == a0311.moves_hash(b) != a0311.moves_hash(c)
    rng = np.random.default_rng(6)
    games = [{"sx": rng.normal(size=(m, 17, 384)).astype(np.float16), "sl": rng.normal(size=(m, 17)).astype(np.float32),
              "so": rng.random((m, 17)) > 0.1, "sa": rng.integers(0, 17, m), "ply": np.arange(m) * 2}
             for m in (3, 0, 5)]
    want = {k: np.concatenate([g[k] for g in games]) for k in games[0]}
    got, lens = a0311.concat_games(list(games))
    assert list(lens) == [3, 0, 5]
    for k, v in want.items():
        assert np.array_equal(got[k], v) and got[k].dtype == v.dtype


def synth_games(n_c: int, n_q: int, rng):
    def game(m):
        so = rng.random((m, 17)) > 0.1
        so[:, 0] = True
        return {"sx": rng.normal(size=(m, 17, 384)).astype(np.float16), "sl": rng.normal(size=(m, 17)).astype(np.float32),
                "so": so, "sa": rng.integers(0, 17, m).astype(np.int64), "ply": np.sort(rng.integers(0, 250, m))}

    gc = [game(int(rng.integers(2, 6))) for _ in range(n_c * 10)]
    owner = np.repeat(np.arange(n_c), 10)
    nq_games = rng.integers(1, 4, n_q)
    gq = [game(int(rng.integers(2, 6))) for _ in range(int(nq_games.sum()))]
    qof = np.repeat(np.arange(n_q), nq_games)
    return gc, owner, gq, qof


@pytest.mark.slow  # 約 13 秒（三次完整的 score_pool）
def test_score_pool_end_to_end_and_same_game_left_out():
    import A0304_position_match_trained as a04
    import torch

    rng = np.random.default_rng(8)
    n_c, n_q = 12, 6
    gc, owner, gq, qof = synth_games(n_c, n_q, rng)
    top = np.stack([rng.permutation(n_c)[:5] for _ in range(n_q)])
    j = int(top[0, 2])
    g = j * 10 + 4  # 題 0 的第一盤和候選 j 的第 5 盤是同一份棋譜
    gq[0] = {k: v.copy() for k, v in gc[g].items()}
    hash_c = [f"c{x}" for x in range(len(gc))]
    hash_q = [f"q{x}" for x in range(len(gq))]
    hash_q[0] = hash_c[g]
    torch.manual_seed(0)
    model = a04.PosMatch()
    games = ([dict(x) for x in gc], [dict(x) for x in gq])
    out, info = a0311.score_pool(games[0], owner, n_c, games[1], qof, n_q, top, model, (4, 32), torch.device("cpu"),
                                 hash_c, hash_q)
    assert set(out) == {"pm_k4", "pm_k32", "pmt"}
    assert info["same game left out"]["pairs in the top lists with a game left out"] == 1
    for M in out.values():
        assert M.shape == (n_q, n_c) and np.isfinite(M).all()
        for i in range(n_q):
            rest = np.setdiff1d(np.arange(n_c), top[i])
            assert np.all(M[i, rest] == M[i, top[i]].min())  # 只在前幾名內排
    # 同樣的輸入、不給雜湊（不排除）：只有 (題 0, 候選 j) 那一格真的變；其他格只差在分組不同造成的最後幾位
    # （候選 j 那一組的題目手少了題 0，矩陣乘法的形狀不同；同樣的輸入重跑仍逐位相同）
    out2, _ = a0311.score_pool([dict(x) for x in gc], owner, n_c, [dict(x) for x in gq], qof, n_q, top, model, (4, 32),
                               torch.device("cpu"))
    others = np.ones((n_q, n_c), bool)
    others[0, j] = False
    others[0, np.setdiff1d(np.arange(n_c), top[0])] = False  # 第 0 列前幾名以外＝最小值，可能跟著變
    for arm in out:
        a, b = out[arm], out2[arm]
        scale = float(np.abs(b[others]).max())
        assert b[0, j] - a[0, j] > 0.1 * scale  # 同一份棋譜留在參考裡，那一對的分數大很多（排除才和留一盤一致）
        assert np.allclose(a[others], b[others], rtol=0, atol=1e-5 * scale)  # 其他格：float32 加總的最後幾位
    out3, _ = a0311.score_pool([dict(x) for x in gc], owner, n_c, [dict(x) for x in gq], qof, n_q, top, model, (4, 32),
                               torch.device("cpu"), hash_c, hash_q)
    for arm in out:
        assert np.array_equal(out[arm], out3[arm])  # 同樣的輸入重跑逐位相同


def test_exclusions_only_for_that_candidate_and_question():
    owner = np.repeat(np.arange(3), 10)
    hash_c = [f"c{x}" for x in range(30)]
    hash_c[13] = "same"  # 候選 1 的第 4 盤
    hash_q = ["q0", "same", "q2"]
    qof = np.array([0, 0, 1])  # 題 0 有兩盤（第 2 盤是那份棋譜），題 1 一盤
    lens = np.full(30, 2)
    rm, rg, qm = a0311.layout(owner, lens, qof, np.full(3, 2), 3, 2)
    top = np.array([[1, 0, 2], [2, 1, 0]])
    excl, info = a0311.exclusions(hash_c, owner, hash_q, qof, rg, top)
    assert set(excl) == {(0, 1)} and info["questions with such a game"] == 1
    assert excl[(0, 1)].sum() == len(rm[1]) - 2 and not excl[(0, 1)][np.flatnonzero(rg[1] == 13)].any()
    assert qm[0][0] == 60 and len(qm[0]) == 4  # 題目的手排在全部候選的手之後


def test_tops_from_variant(tmp_path):
    rng = np.random.default_rng(9)
    F = {p: rng.normal(size=(8, 20)) for p in ("pub", "priv")}
    arr = {}
    for p, f in F.items():
        arr[f"{p}__fused"], arr[f"{p}__final"] = f, snorm_scores(f, 10)
        arr[f"{p}__cands"] = np.array([f"{p}_p_{i}" for i in range(20)])
        arr[f"{p}__qids"] = np.array([f"{p}_q_{i}" for i in range(8)])
    np.savez(tmp_path / "fused_scores.npz", **arr)
    v = {"label": "x", "sha256": "abc",
         "pools": {p: {"k": 10, "assign": {"mode": "auto", "assigned": False}} for p in ("pub", "priv")}}
    (tmp_path / "variant.json").write_text(json.dumps(v), encoding="utf-8")
    tops, info = a0311.tops_from_variant(tmp_path, ("pub", "priv"), 10)
    for p in ("pub", "priv"):
        assert np.array_equal(tops[f"{p}__top"], a03.top_from_matrix(snorm_scores(F[p], 10), 10))
        assert info["pools"][p]["snorm equals final"]
    arr["pub__final"] = arr["pub__final"] + 1.0
    np.savez(tmp_path / "fused_scores.npz", **arr)
    with pytest.raises(SystemExit):
        a0311.tops_from_variant(tmp_path, ("pub",), 10)
