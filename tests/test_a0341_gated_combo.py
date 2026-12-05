"""maxsim 只接 1～2 盤題、R7 只接 2 盤以上（analysis/A0341_gated_combo.py）：只留 1～2 盤題的矩陣把 3 盤以上的列設 0、
融合後那幾列逐位不變；拼列與 R7 只動該動的列；sur 換法和照定義直接寫的相同；合成分數上的端到端標成 slow。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("a0341", ROOT / "analysis" / "A0341_gated_combo.py")
a0341 = importlib.util.module_from_spec(spec)
sys.modules["a0341"] = a0341
spec.loader.exec_module(a0341)  # 也把 analysis/、src/ 放進 sys.path

import A0336_reciprocal_rerank as r7

from aicup_go.player.fusion import combine, zscore_rows


def test_gate_rows_zero_only_the_three_plus_game_rows_and_fusion_adds_exactly_zero():
    rng = np.random.default_rng(2)
    ng = np.array([1, 2, 3, 5, 1, 5, 2, 3])
    s = rng.normal(size=(8, 12))
    g = a0341.gate_rows(s, ng)
    assert np.array_equal(g[ng <= 2], s[ng <= 2]) and (g[ng > 2] == 0).all()
    assert np.array_equal(zscore_rows(g)[ng > 2], np.zeros((4, 12)))  # 整列 0：z 給 0，不是 NaN
    others = [rng.normal(size=(8, 12)) for _ in range(3)]
    w = [1.0, 0.5, 2.0]
    without = combine(others, w)
    with_ms = combine([*others, g], [*w, 3.0])
    assert np.array_equal(with_ms[ng > 2], without[ng > 2])  # 3 盤以上的列逐位不變
    assert not np.array_equal(with_ms[ng <= 2], without[ng <= 2])


def test_splice_and_r7_touch_only_the_rows_they_should():
    rng = np.random.default_rng(3)
    n, c = 40, 50
    ng = rng.choice([1, 2, 3, 5], size=n)
    S_A = rng.normal(size=(n, c))
    S_B = S_A + rng.normal(size=(n, c))
    Q = S_A + rng.normal(size=(n, c))
    P = rng.normal(size=(c, c))
    S, G, _ = a0341.splice_and_r7(S_A, S_B, Q, P, ng, 0.5)
    assert np.array_equal(S[ng > 2], S_A[ng > 2]) and np.array_equal(S[ng <= 2], S_B[ng <= 2])
    assert np.array_equal(G[ng == 1], S[ng == 1])  # 1 盤題 R7 不動
    full, _ = r7.apply_r7(S, Q, P, 0.5)
    assert np.array_equal(G[ng >= 2], full[ng >= 2])  # 2 盤以上＝reciprocal_rerank 的 R7
    assert not np.array_equal(G[ng >= 2], S[ng >= 2])
    S0, G0, _ = a0341.splice_and_r7(S_A, S_A, Q, P, ng, 0.0)
    assert S0 is S_A and G0 is S_A  # 兩個份量都 0：同一個物件（逐位不變）
    S1, G1, _ = a0341.splice_and_r7(S_A, S_B, Q, P, ng, 0.0)
    assert G1 is S1 and np.array_equal(S1[ng > 2], S_A[ng > 2])


def test_sur_shift_is_o1s_family_swap():
    rng = np.random.default_rng(4)
    names = [f"h{i}" for i in range(17)]
    part = {"w0": {**{m: float(rng.uniform(0.5, 1)) for m in names}, "other": 2.0},
            "z": {m: rng.normal(size=(6, 9)) for m in [*names, "other"]}}
    fam = rng.normal(size=(6, 9)).astype(np.float32)
    rest = part["w0"]["other"] * part["z"]["other"]
    fam0 = sum(part["w0"][m] * part["z"][m] for m in names)
    for al in (0.25, 0.75, 1.0):
        o1 = rest + (1 - al) * fam0 + al * fam.astype(np.float64)  # 照定義直接寫
        mine = rest + fam0 + a0341.sur_shift(part, fam, al, names)
        assert np.allclose(mine, o1, atol=1e-12)
    assert not a0341.sur_shift(part, fam, 0.0, names).any()
    with pytest.raises(SystemExit):
        a0341.sur_shift(part, fam, 0.75, [*names, "missing"])
