"""依題目盤數拼接最後分數：maxsim 只加在 1～2 盤題，候選輪廓重排（R7）只動 2 盤以上的題。

maxsim 矩陣逐列 z 之後乘份量，只加在 1～2 盤題的融合（修正包 A、s-norm 之前）；3 盤以上的題用不含 maxsim 的最後分數
（修正包 A 的斜率與 s-norm 是整池算的）。R7（``reciprocal_rerank``）只在 2 盤以上的題重排前 10 名，題目輪廓＝拿掉 e25 頭
與 maxsim 的 s-norm 前分數。子指令：``profile``（候選輪廓 → ``r7_profile_sur.npz``）、``gate-matrix``（maxsim 正式題矩陣
只留 1～2 盤題的列）。拼列與 R7（``splice_and_r7``）由 ``typed_exclusion apply`` 呼叫。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True  # import 其他分析程式時不留 __pycache__
ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "analysis")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

POOLS = ("pub", "priv")
MAXSIM_TEST_SHA = "ff34d34d7baa33e7e0639dfb7852fe682ee672d05e2836a2887e07a608e1d603"  # maxsim 正式題矩陣的 SHA-256
MAXSIM_TEST = "runs/20261122-224442_e0174/test/maxsim_test.npz"  # maxsim 正式題矩陣
SUR_FAM = {"pub": ("runs/20261123-0019_e0182/o1_tmp_copy/kh/fam_sur_pub.npz",
                   "fc2afa2f4c3f80281198ca745ca609372eb55d915b6e29e8ce3e1faf3cc11361"),
           "priv": ("runs/20261123-0019_e0182/o1_tmp_copy/kh/fam_sur_priv.npz",
                    "24453ab517439ec64caf045958b27e629c019fd4134d378ee5c51225e1ed8def")}
E0183_PROFILE = ("runs/20261123-001420_e0183/profile/r7_profile.npz",
                 "0fae6a7cef3c1d011555c618790b25a6dbac73643a95bb3052f6f414856ce74e")
ALPHA = 0.75  # sur 的 α（每池都用這個值）
MAXSIM_MAX_GAMES = 2  # maxsim 只接 1～2 盤題
R7_MIN_GAMES = 2  # R7 只接 2 盤以上


def say(*x) -> None:
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def resolve(path: str | Path) -> Path:
    return Path(path) if Path(path).is_absolute() else ROOT / path


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(resolve(path), "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_array(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def need_sha(path: str, want: str) -> Path:
    f = resolve(path)
    got = sha256(f)
    if got != want:
        from aicup_go.common.repro import sha_mismatch

        sha_mismatch(f"{path} 的 SHA-256 是 {got[:12]}…，不是 {want[:12]}…")
    return f


def heads17() -> list[str]:
    """17 個比對頭成員（pkg13 的名字，``heads17.json`` 的順序＝算原家族的加總順序）。"""
    names = list(json.loads((ROOT / "configs/khead_rounds/heads17.json").read_text(encoding="utf-8")))
    if len(names) != 17:
        raise SystemExit(f"heads17.json：{len(names)} 個頭（應該 17）")
    return names


def sur_shift(part: dict, fam: np.ndarray, alpha: float, names: list[str]) -> np.ndarray:
    """α ×（sur 家族 − 原家族）＝把底裡 17 個比對頭換成 (1−α)·原本＋α·sur 版（原家族＝
    Σ pkg13 份量 × 逐列 z，同一個加總順序）。"""
    missing = [m for m in names if m not in part["w0"]]
    if missing:
        raise SystemExit(f"底裡沒有比對頭 {missing}")
    fam0 = sum(part["w0"][m] * part["z"][m] for m in names)
    return alpha * (np.asarray(fam, np.float64) - fam0)


# ---- profile：組版用的候選輪廓 -----------------------------------------------------------------------------------

PROFILE_NAME = "r7_profile_sur.npz"


def cmd_profile(a) -> int:
    """每池候選輪廓＝含 sur 的組合底的 1 盤十折 s-norm 前分數（float32 精度）的十折平均。另算 α 0 的版本，
    要和參考的 ``r7_profile.npz`` 逐位相同（同一條路）。"""
    import A0311_player_bundle as a11
    import judge_vocab as jv
    from A0262_readout_fix_a import FIX, apply_fix

    from aicup_go.common.repro import git_state, require_hash_seed

    require_hash_seed()
    t0 = time.time()
    alpha = float(a.alpha)
    names = heads17()
    fams = {p: np.load(need_sha(*SUR_FAM[p]), allow_pickle=False) for p in POOLS}
    pre0, preA = {}, {}
    for p, split, part, bases, _ in jv.parts({}, one_game_only=True):
        f = bases["all"]
        D = sur_shift(part, fams[p][f"{p}_{split}"], alpha, names)
        for store, ff in ((pre0, f), (preA, f + D)):
            pre, _ = apply_fix(ff, part["centred"], part["dm"], FIX["s_coef"], FIX["dm_coef"])
            store[(p, split)] = np.asarray(pre, np.float32)
        say(f"{p} {split}")
    with np.load(resolve(a11.PKG) / "meta.npz", allow_pickle=False) as m:
        cands = {p: np.asarray(m[f"cands_{p}"]) for p in POOLS}
    from aicup_go.common.repro import new_weights

    ref = None
    if not new_weights():
        if resolve(E0183_PROFILE[0]).exists():
            ref = np.load(need_sha(*E0183_PROFILE), allow_pickle=False)
        else:
            say(f"提醒：沒有 {E0183_PROFILE[0]}，略過和它的逐位比對")
    arrays, same = {}, {}
    for p in POOLS:
        P0 = np.stack([pre0[(p, f"k1f{f}")].astype(np.float64) for f in range(10)]).mean(axis=0)
        PA = np.stack([preA[(p, f"k1f{f}")].astype(np.float64) for f in range(10)]).mean(axis=0)
        if ref is None:
            same[p] = None
        else:
            same[p] = bool(np.array_equal(P0, ref[f"{p}__profile"]) and np.array_equal(cands[p], ref[f"{p}__cands"]))
        if same[p] is False:
            raise SystemExit(f"{p}：α 0 的輪廓和參考的 r7_profile.npz 不同")
        arrays[f"{p}__profile"] = PA
        arrays[f"{p}__cands"] = cands[p]
    if ref is not None:
        ref.close()
    out = resolve(a.out)
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / PROFILE_NAME, **arrays)
    fsha = sha256(out / PROFILE_NAME)
    (out / "SHA256SUMS").write_text(f"{fsha}  {PROFILE_NAME}\n", encoding="utf-8")
    info = {"a0341": "profile", "file": PROFILE_NAME, "sha256": fsha, "alpha (sur)": alpha,
            "what": ("每池候選輪廓：組合底（上傳版扣掉 E25）＋sur 換法的 1 盤十折 s-norm 前分數（float32 精度）的十折平均；"
                     "列＝候選、欄＝600 位候選（官方 ID 在 <池>__cands）"),
            "array sha256": {p: sha_array(arrays[f"{p}__profile"]) for p in POOLS},
            "self check: alpha 0 = the reference r7_profile.npz (bitwise)": same,
            "inputs sha256": {**{f"sur family {p}": SUR_FAM[p][1] for p in POOLS}, "reference profile": E0183_PROFILE[1]},
            "state": {k: v for k, v in git_state(ROOT).items() if k in ("commit", "branch", "dirty")},
            "seconds": round(time.time() - t0, 1)}
    write_json(out / "profile.json", info)
    say(f"寫好 {out / PROFILE_NAME}（{fsha[:12]}…，{info['seconds']} 秒）")
    return 0


# ---- gate-matrix：只留 1～2 盤題的 maxsim 正式題矩陣 -----------------------------------------------------------

def games_per_question(run: Path) -> dict[str, tuple[list[str], np.ndarray]]:
    """canon 檔：每池 (題目 ID 清單, 每題幾盤)。"""
    from aicup_go.bench.layout import player_test_file
    from aicup_go.submit.formats import read_questions

    out = {}
    for p in POOLS:
        qs = read_questions(run / "canon/player" / player_test_file(p))
        out[p] = ([q.question_id for q in qs], np.array([len(q.sgfs) for q in qs], dtype=np.int64))
    return out


def gate_rows(scores: np.ndarray, ngames: np.ndarray, max_games: int = MAXSIM_MAX_GAMES) -> np.ndarray:
    """盤數 > max_games 的列設 0（``official_check variant`` 的 zscore_rows 對整列 0 給 0 → 那幾列加 0）。"""
    out = np.array(scores, dtype=np.float64, copy=True)
    out[np.asarray(ngames) > max_games] = 0.0
    return out


def cmd_gate_matrix(a) -> int:
    from aicup_go.common.repro import git_state

    src = need_sha(a.input, MAXSIM_TEST_SHA)
    gq = games_per_question(resolve(a.run))
    out = resolve(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "maxsim_test_k12.npz"
    if f.exists():
        raise SystemExit(f"{f} 已經存在")
    arrays, info = {}, {}
    with np.load(src, allow_pickle=False) as z:
        for p in POOLS:
            qids, ng = gq[p]
            if list(z[f"{p}__qids"]) != qids:
                raise SystemExit(f"{p}：maxsim 真題矩陣的題目順序不是 canon 檔的")
            s = np.asarray(z[f"{p}__scores"], dtype=np.float64)
            g = gate_rows(s, ng)
            on = ng <= MAXSIM_MAX_GAMES
            if not (np.array_equal(g[on], s[on]) and (g[~on] == 0).all() and np.isfinite(g).all()):
                raise SystemExit(f"{p}：只留 1～2 盤題的核對不符")
            arrays[f"{p}__scores"], arrays[f"{p}__cands"], arrays[f"{p}__qids"] = g, z[f"{p}__cands"], z[f"{p}__qids"]
            info[p] = {"questions by games": {str(k): int((ng == k).sum()) for k in sorted(set(ng.tolist()))},
                       "rows kept (1-2 games)": int(on.sum()), "rows set to 0 (3+ games)": int((~on).sum())}
    np.savez(f, **arrays)
    rep = {"a0341": "gate-matrix", "input": a.input, "input sha256": MAXSIM_TEST_SHA,
           "output": str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f), "sha256": sha256(f),
           "pools": info, "state": {k: v for k, v in git_state(ROOT).items() if k in ("commit", "branch", "dirty")}}
    write_json(out / "gate.json", rep)
    (out / "SHA256SUMS").write_text(f"{rep['sha256']}  maxsim_test_k12.npz\n", encoding="utf-8")
    say(f"寫好 {f}（{rep['sha256'][:12]}…）：{json.dumps(info, ensure_ascii=False)}")
    return 0


# ---- 拼列與 R7 ------------------------------------------------------------------------------------------------

def splice_and_r7(S_A: np.ndarray, S_B: np.ndarray, Q: np.ndarray, P: np.ndarray, ngames: np.ndarray,
                  w_r7: float) -> tuple[np.ndarray, np.ndarray, dict]:
    """1～2 盤題的列用 S_B（含 maxsim），3 盤以上用 S_A（不含 maxsim）；R7 只動 2 盤以上的列。回傳 (S, G, 中間量)。
    兩個份量都 0（S_A is S_B、w_r7 0）時 G 就是 S_A（同一個物件）。"""
    import A0336_reciprocal_rerank as r7

    ngames = np.asarray(ngames)
    on_m = (ngames <= MAXSIM_MAX_GAMES)[:, None]
    S = S_A if S_B is S_A else np.where(on_m, S_B, S_A)
    G, mid = r7.apply_r7(S, Q, P, w_r7)
    if w_r7:
        G = np.where((ngames >= R7_MIN_GAMES)[:, None], G, S)
    return S, G, mid


# ---- main ------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    rest: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("profile", help="R7 用的候選輪廓檔（r7_profile_sur.npz）")
    pr.add_argument("--alpha", type=float, default=ALPHA)
    pr.add_argument("--out", required=True, help="新的資料夾（runs/ 底下）")
    g = sub.add_parser("gate-matrix", help="只留 1～2 盤題的 maxsim 真題矩陣")
    g.add_argument("--input", default=MAXSIM_TEST)
    g.add_argument("--run", default="runs/20261119-162637_player-v2")
    g.add_argument("--out", default="runs/e0186-gate")
    a = ap.parse_args(argv)
    if rest:
        raise SystemExit(f"{a.cmd} 不吃 -- 後面的參數")
    return {"profile": cmd_profile, "gate-matrix": cmd_gate_matrix}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
