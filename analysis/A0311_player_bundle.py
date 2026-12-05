"""五個小成員的合包：以固定的相對份量 r 一起加進融合，每池只選一個總份量 s。

成員：e39opp（tilt，對手那一方）、e39mid（tilt，主幹第 10 塊）、e43bil（共用偏好模型 bilinear）、e59pm（參考局面比對）、
e60pmt（參考局面比對・訓練版），各池的臂與 r 見 ``MEMBERS``。合包＝Σ_m s·r_m·zscore_rows(M_m)，接在底（pkg13 融合＋
tilt）之後，再修正包 A → s-norm → 名次。子指令：``test-top``（組版融合分數的每題前 10 名 → ``top10_test.npz``）、
``test-pm``（正式題的 pm_k4、pm_k32、pmt 矩陣，只對前 10 名打分）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import A0303_position_match as a03
from A0259_official_check import POOLS

PKG = "runs/server4/20261120-094830_a0259/logo"
TILT = "runs/server1/20261121-070639_a0271/tilt.npz"
TEST_DIR = "data/raw/test/20261108/player"
RUN = "runs/20261119-162637_player-v2"
TILT_WEIGHT = 6.0
E46 = {"pub": ("runs/server4/20261121-e46-merged/opp_lse.npz", 0.25,
               "4d2f03dbff310dfb51023fbe9b5e78a956840e5b11d0646cad77b09b29bcf544")}  # public 底加的對手下法相似度成員（opp_lse，份量 0.25）
TOP_N = 10
TEST_KS = (4, 32)  # 參考局面比對各池用到的 K
TEST_SEED = 20261168  # test-pm 的隨機局面臂種子（組版不用；和 position_match 的函式走同一條路）

# 成員名單。what＝說明；loo＝官方候選留一盤矩陣；test＝正式題矩陣資料夾裡的相對路徑。
MEMBERS = (
    {"name": "e39opp", "r": 0.75, "what": "tilt：對手那一側的折衷版", "arm": {"pub": "λ 1", "priv": "λ 0.3"},
     "loo": {"pub": "runs/server1/20261121-125745_a0271-e39opp-l1/tilt.npz",
             "priv": "runs/server1/20261121-121845_a0271-e39opp-l0.3/tilt.npz"},
     "sha256": {"pub": "1166bee1d4c239a3302e4e5b2b1eb3877574d8a5eb2508010fdab067e6a6a00c",
                "priv": "7c567ae2c6083bfae9b7a5b38347ef1dde8f40cfe895a2602ff4f3d0f94a7885"},
     "test": {"pub": "e39opp/tilt_test.npz", "priv": "e39opp/tilt_test.npz"}},
    {"name": "e39mid", "r": 1.0, "what": "tilt：主幹第 10 塊（rconv10.out）的折衷版", "arm": {"pub": "λ 0.3", "priv": "λ 1"},
     "loo": {"pub": "runs/server3/20261121-124149_a0271-e39mid-l0.3/tilt.npz",
             "priv": "runs/server3/20261121-133049_a0271-e39mid-l1/tilt.npz"},
     "sha256": {"pub": "61138982ef44062824a1398f2065fdd652758012d455ede4a3d9eb95244f5d15",
                "priv": "3d023ca635f60f21f0d688885336034d8fda64f5f1ae7a2b09d5c201b534ee2f"},
     "test": {"pub": "e39mid/tilt_test.npz", "priv": "e39mid/tilt_test.npz"}},
    {"name": "e43bil", "r": 2.0, "what": "共用偏好模型（bilinear 臂）", "arm": {"pub": "bilinear", "priv": "bilinear"},
     "loo": {"pub": "runs/server3/a0286-official-p1000/bilinear/pref.npz",
             "priv": "runs/server3/a0286-official-p1000/bilinear/pref.npz"},
     "sha256": {"pub": "628a8f899dca2959170f9ba851724e6c17e4beeaf897c81da515d654078444dc",
                "priv": "628a8f899dca2959170f9ba851724e6c17e4beeaf897c81da515d654078444dc"},
     "test": {"pub": "e43/bilinear/pref_test.npz", "priv": "e43/bilinear/pref_test.npz"}},
    {"name": "e59pm", "r": 0.25, "what": "參考局面比對（不訓練）", "arm": {"pub": "pm_k32", "priv": "pm_k4"},
     "loo": {"pub": "runs/server1/20261122-032408_a0303/pm_k32.npz",
             "priv": "runs/server1/20261122-032408_a0303/pm_k4.npz"},
     "sha256": {"pub": "3c01444fd7cea0aabf625fb1e458357024d3989bd179471699648f0c737b2abe",
                "priv": "8f2179e2b4dc88618618573c6d1757f5444371e50780a0b26675e1f5f1be5abe"},
     "test": {"pub": "e5960/pm_k32.npz", "priv": "e5960/pm_k4.npz"}},
    {"name": "e60pmt", "r": 0.25, "what": "參考局面比對・訓練版（最後一步）", "arm": {"pub": "pmt", "priv": "pmt"},
     "loo": {"pub": "runs/server1/20261122-051913_e0160-official/official/pmt.npz",
             "priv": "runs/server1/20261122-051913_e0160-official/official/pmt.npz"},
     "sha256": {"pub": "a48272d5c0601473bb3c9ac5f701d5a07c664a94ece011cac0bdc39aa100bef9",
                "priv": "a48272d5c0601473bb3c9ac5f701d5a07c664a94ece011cac0bdc39aa100bef9"},
     "test": {"pub": "e5960/pmt.npz", "priv": "e5960/pmt.npz"}},
)


def say(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def resolve(path: str | Path) -> Path:
    return Path(path) if Path(path).is_absolute() else ROOT / path


def sha256_file(path: Path) -> str:
    return a03.sha256_file(path)


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


# ---- 融合（和 position_match 同一套算法、同樣的加總順序）----------------------------------------------------

def base_sum(part: dict, tilt_weight: float) -> np.ndarray:
    """底的融合（修正包 A 之前）：pkg13 成員原份量＋tilt，``official_check.fuse_matrix`` 的加總順序。"""
    from A0259_official_check import fuse_matrix

    return fuse_matrix(part["z"], {**part["w0"], "+tilt": tilt_weight}, None)


# ---- 成員矩陣 ---------------------------------------------------------------------------------------

def load_members(members, check_sha: bool) -> dict:
    files: dict = {}
    seen: dict[str, str] = {}
    for m in members:
        files[m["name"]] = {}
        for p in POOLS:
            path = resolve(m["loo"][p])
            if not path.exists():
                raise SystemExit(f"{m['name']} {p}：沒有 {path}")
            if check_sha:
                h = seen.get(str(path)) or sha256_file(path)
                seen[str(path)] = h
                if h != m["sha256"][p]:
                    from aicup_go.common.repro import sha_mismatch

                    sha_mismatch(f"{m['name']} {p}：{path} 的 SHA-256 {h[:12]}… 和登記的 {m['sha256'][p][:12]}… 不同")
            files[m["name"]][p] = np.load(path, allow_pickle=False)
    return files


# ---- test-top：組版融合分數的前 10 名 ---------------------------------------------------------------------

def tops_from_variant(vdir: Path, pools, n_top: int = TOP_N) -> tuple[dict, dict]:
    """``readout_fix_a variant`` 的 ``fused_scores.npz``（``<p>__fused``＝修正包 A 之後、s-norm 之前）→ s-norm
    （variant.json 的 k）→ 每題前 n_top 名（同分取編號小的）。沒有指派時 s-norm 的結果要和 ``<p>__final`` 逐位相同。"""
    from aicup_go.player.assign import snorm_scores

    v = json.loads((vdir / "variant.json").read_text(encoding="utf-8"))
    arrays, info = {}, {"variant": str(vdir), "label": v.get("label"), "variant csv sha256": v.get("sha256"),
                        "fused_scores sha256": sha256_file(vdir / "fused_scores.npz"), "pools": {}}
    with np.load(vdir / "fused_scores.npz", allow_pickle=False) as z:
        for p in pools:
            F = np.asarray(z[f"{p}__fused"], np.float64)
            k = int(v["pools"][p]["k"])
            assigned = bool(v["pools"][p]["assign"].get("assigned"))
            S = snorm_scores(F, k) if k else F
            same = bool(np.array_equal(S, np.asarray(z[f"{p}__final"], np.float64)))
            if not assigned and not same:
                raise SystemExit(f"{p}：s-norm 重算和 variant 的 final 不同（沒有指派時應該相同）")
            arrays[f"{p}__top"] = a03.top_from_matrix(S, n_top).astype(np.int32)
            arrays[f"{p}__cands"] = np.asarray(z[f"{p}__cands"])
            arrays[f"{p}__qids"] = np.asarray(z[f"{p}__qids"])
            info["pools"][p] = {"k": k, "assigned": assigned, "snorm equals final": same, "questions": int(F.shape[0]),
                                "candidates": int(F.shape[1])}
    return arrays, info


def cmd_test_top(a) -> int:
    from aicup_go.common.repro import git_state, require_hash_seed

    require_hash_seed()
    out = resolve(a.out)
    if out.exists():
        raise SystemExit(f"{out} 已經有了")
    out.parent.mkdir(parents=True, exist_ok=True)
    pools = tuple(x for x in POOLS if x in a.pools.split(","))
    arrays, info = tops_from_variant(resolve(a.variant), pools, a.n)
    np.savez(out, **arrays)
    info.update({"n": a.n, "file": str(out), "sha256": sha256_file(out), "git": git_state(ROOT)})
    write_json(out.with_suffix(".json"), info)
    say(f"寫好 {out}（{info['sha256'][:12]}…）：底 {info['label']}")
    return 0


# ---- test-pm：參考局面比對（含訓練版）的正式題版 -------------------------------------------------------

def moves_hash(sgf: str) -> str:
    """一盤的手順（黑白、落點）的雜湊：同一份棋譜（例如兩位棋手各一方）拿到同一個值，不看 SGF 的其他欄位。"""
    from aicup_go.common.moves import game_points

    c, pts = game_points(sgf)
    return hashlib.sha256(np.asarray(c, np.int8).tobytes() + b"|" + np.asarray(pts, np.int16).tobytes()).hexdigest()


def concat_games(games: list, keys=("sx", "sl", "so", "sa", "ply")) -> tuple[dict, np.ndarray]:
    """每盤的陣列照盤的順序串起來（同 ``style_tilt_official.save_cache`` 的串法與型別），串好一盤就放掉那一盤（list 裡換成 None）。"""
    lens = np.array([len(g["sa"]) for g in games], np.int64)
    total = int(lens.sum())
    out = {}
    for k in keys:
        dt = np.result_type(*sorted({g[k].dtype for g in games}, key=str))  # 和 np.concatenate 的型別提升相同
        out[k] = np.empty((total, *games[0][k].shape[1:]), dt)
    pos = 0
    for i in range(len(games)):
        m = int(lens[i])
        for k in keys:
            out[k][pos:pos + m] = games[i][k]
        pos += m
        games[i] = None
    return out, lens


def whiten_stats(desc, dev, fisher, valid, lam: float = a03.LAM, metric: str = "mahal"):
    """``position_match.finish_arrays`` 用的統計（局面描述的平均、偏離的平均、(F/手數 + λI)^(−1/2)），算法相同；只用候選盤算。"""
    n, dim = dev.shape
    mu_e = desc.mean(axis=0, dtype=np.float64)
    mu_d = dev[valid].mean(axis=0, dtype=np.float64) if valid.any() else np.zeros(dim)
    F = fisher / max(n, 1)
    val, vec = np.linalg.eigh(F + lam * np.eye(dim))
    if metric == "mahal":
        W = ((vec / np.sqrt(val)) @ vec.T).astype(np.float32)
    elif metric == "plain":
        W = np.eye(dim, dtype=np.float32)
    else:
        raise SystemExit(f"metric {metric}")
    return mu_e, mu_d, W


def whiten_apply(desc, dev, valid, st, chunk: int = 65536) -> None:
    """（就地）把候選盤算出的統計套到別的手（題目盤）上；和 `finish_arrays` 的轉換逐字相同。"""
    mu_e, mu_d, W = st
    n = len(dev)
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        x = desc[lo:hi] - mu_e.astype(np.float32)
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        desc[lo:hi] = np.where(norm > 0, x / np.where(norm > 0, norm, 1.0), 0.0)
        y = (dev[lo:hi] - mu_d.astype(np.float32)) @ W
        dev[lo:hi] = np.where(valid[lo:hi, None], y, 0.0)


def ref_keep(excl: dict | None, i: int, j: int):
    return None if not excl else excl.get((i, j))


def pair_scores(desc, dev, qm, rm, rg, top: np.ndarray, ks, seed: list[int], n_cands: int, excl: dict | None = None):
    """``position_match.split_scores`` 的一般化（題數可以不等於候選數）：每列 i 對 top[i] 那幾位候選的各臂分數 (題數, T)。
    excl[(i, j)]＝那一對要留下的 j 參考手（布林），其他照 `split_scores` 的分組、順序與亂數（方陣、沒有 excl 時逐位相同）。"""
    nq, T = top.shape
    arms = a03.arms_of(ks)
    S = {a: np.zeros((nq, T)) for a in arms}
    rows_of: list[list[tuple[int, int]]] = [[] for _ in range(n_cands)]
    for i in range(nq):
        for c, j in enumerate(top[i]):
            rows_of[int(j)].append((i, c))
    for j in range(n_cands):
        pairs = rows_of[j]
        if not pairs:
            continue
        plain = [(i, c) for i, c in pairs if ref_keep(excl, i, j) is None]
        groups = [(plain, rm[j], rg[j])]
        for i, c in pairs:
            keep = ref_keep(excl, i, j)
            if keep is not None:
                groups.append(([(i, c)], rm[j][keep], rg[j][keep]))
        for grp, rmj, rgj in groups:
            if not grp or len(rmj) == 0:
                continue
            er, dr = desc[rmj], dev[rmj]
            Q = np.concatenate([qm[i] for i, _ in grp])
            lab = np.repeat(np.arange(len(grp)), [len(qm[i]) for i, _ in grp])
            rng = np.random.default_rng([*seed, j])
            acc = {a: np.zeros(len(grp)) for a in arms}
            for lo in range(0, len(Q), a03.BLOCK):
                qb = Q[lo:lo + a03.BLOCK]
                sc, _ = a03.move_scores(dev[qb], desc[qb], dr, er, rgj, ks, rng)
                for a in arms:
                    acc[a] += np.bincount(lab[lo:lo + a03.BLOCK], weights=sc[a], minlength=len(grp))
            ii = np.array([i for i, _ in grp])
            cc = np.array([c for _, c in grp])
            for a in arms:
                S[a][ii, cc] = acc[a]
    return S


def pmt_scores(model, desc, dev, valid, phase, qm, rm, rg, top: np.ndarray, device, excl: dict | None = None) -> np.ndarray:
    """``position_match_trained.split_official`` 的主臂（題數可以不等於候選數；不算隨機局面對照）：每列 i 對 top[i] 的分數 (題數, T)。"""
    import A0304_position_match_trained as a04
    import torch

    nq, T = top.shape
    S = np.zeros((nq, T))
    with torch.no_grad():
        for i in range(nq):
            refs, rgs = [], []
            for j in (int(x) for x in top[i]):
                keep = ref_keep(excl, i, j)
                refs.append(rm[j] if keep is None else rm[j][keep])
                rgs.append(rg[j] if keep is None else rg[j][keep])
            b = a04.pack(desc, dev, valid, phase, qm[i], refs, rgs, None, device=device)
            S[i] = model.total(model.per_move(b)).double().cpu().numpy()
    return S


def restricted_rect(S: np.ndarray, top: np.ndarray, n_cands: int) -> np.ndarray:
    """(題數, T) → (題數, 候選數)：top[i] 那幾欄放分數，其他欄＝該列 T 個分數的最小值（``position_match.restricted`` 的長方形版）。"""
    nq = len(top)
    M = np.repeat(S.min(axis=1)[:, None], n_cands, axis=1)
    M[np.arange(nq)[:, None], top] = S
    return M.astype(np.float32)


def layout(owner: np.ndarray, lens_c: np.ndarray, qof: np.ndarray, lens_q: np.ndarray, n_cands: int, n_q: int):
    """合併的手（候選盤在前、題目盤在後）裡：每位候選全部參考手 rm[j] 與它們屬於哪一盤 rg[j]（候選盤的編號），
    每題的手 qm[i]，與每盤的手的範圍。"""
    off_c = np.concatenate([[0], np.cumsum(lens_c)]).astype(np.int64)
    off_q = np.concatenate([[0], np.cumsum(lens_q)]).astype(np.int64) + off_c[-1]

    def moves(off, games):
        if len(games) == 0:
            return np.zeros(0, np.int64)
        return np.concatenate([np.arange(off[g], off[g + 1]) for g in games])

    cg = [np.flatnonzero(owner == j) for j in range(n_cands)]
    rm = [moves(off_c, g) for g in cg]
    rg = [np.repeat(g, lens_c[g]) for g in cg]
    qm = [moves(off_q, np.flatnonzero(qof == i)) for i in range(n_q)]
    return rm, rg, qm


def exclusions(hash_c: list[str], owner: np.ndarray, hash_q: list[str], qof: np.ndarray, rg: list[np.ndarray],
               top: np.ndarray) -> tuple[dict, dict]:
    """題目盤和候選盤是同一份棋譜時：(題 i, 候選 j) → j 的參考手要留下的布林（拿掉那幾盤）。只對 top 裡的配對。"""
    by_hash: dict[str, list[int]] = defaultdict(list)
    for g, h in enumerate(hash_c):
        by_hash[h].append(g)
    same = defaultdict(set)  # 題 → 同棋譜的候選盤
    for gi, h in enumerate(hash_q):
        for g in by_hash.get(h, ()):
            same[int(qof[gi])].add(g)
    excl = {}
    for i, games in same.items():
        for j in (int(x) for x in top[i]):
            mine = [g for g in games if owner[g] == j]
            if mine:
                excl[(i, j)] = ~np.isin(rg[j], mine)
    dup_c = sum(len(v) - 1 for v in by_hash.values() if len(v) > 1)
    info = {"question games equal to a candidate game": int(sum(h in by_hash for h in hash_q)),
            "questions with such a game": len(same), "pairs in the top lists with a game left out": len(excl),
            "candidate games repeated inside the pool": int(dup_c)}
    return excl, info


def score_pool(games_c: list, owner: np.ndarray, n_cands: int, games_q: list, qof: np.ndarray, n_q: int,
               top: np.ndarray, model, ks, device, hash_c: list[str] | None = None, hash_q: list[str] | None = None,
               seed: tuple = (TEST_SEED, 0)) -> tuple[dict, dict]:
    """一池：候選盤（候選順序 × 遊戲編號，每位候選全部的盤都當參考）與題目盤 → pm_k{ks}、pmt 的 (題數 × 候選數) 矩陣
    （只排 top 那幾位，其他＝該列最小值）。標準化與白化只用候選盤（＝留一盤用的那一池全部候選盤）。"""
    import A0271_style_tilt_official as t71
    import A0304_position_match_trained as a04

    t0 = time.time()
    if top.shape[0] != n_q or top.max() >= n_cands or len(owner) != len(games_c) or len(qof) != len(games_q):
        raise SystemExit(f"名單形狀 {top.shape}、題數 {n_q}、候選數 {n_cands}、盤數對不上")
    if any(len(set(row.tolist())) != len(row) for row in top):
        raise SystemExit("名單的同一列有重複的候選")
    C, lens_c = concat_games(games_c)
    Q, lens_q = concat_games(games_q)
    off_c = np.concatenate([[0], np.cumsum(lens_c)]).astype(np.int64)
    views = [{"sx": C["sx"][off_c[g]:off_c[g + 1]], "so": C["so"][off_c[g]:off_c[g + 1]]} for g in range(len(lens_c))]
    mu, sd, _ = t71.pool_stats(views, "raw384")  # 和 tilt、position_match 同一套標準化（該池全部候選點）
    del views
    dc, vc, fc, okc = a03.move_arrays(C["sx"], C["sl"], C["so"], C["sa"], mu, sd)
    outside = float(np.asarray(C["so"][:, a03.TOP16]).mean()) if len(C["so"]) else 0.0
    del C["sx"]
    dq, vq, _, okq = a03.move_arrays(Q["sx"], Q["sl"], Q["so"], Q["sa"], mu, sd)
    del Q["sx"]
    st = whiten_stats(dc, vc, fc, okc)
    finfo = a03.finish_arrays(dc, vc, fc, okc, a03.LAM, "mahal")  # 候選盤：和留一盤逐字相同
    whiten_apply(dq, vq, okq, st)  # 題目盤：套同一組統計
    desc, dev = np.concatenate([dc, dq]), np.concatenate([vc, vq])
    valid = np.concatenate([okc, okq])
    phase = a04.phase_of(np.concatenate([C["ply"], Q["ply"]]))
    del dc, dq, vc, vq
    rm, rg, qm = layout(owner, lens_c, qof, lens_q, n_cands, n_q)
    excl, xinfo = (exclusions(hash_c, owner, hash_q, qof, rg, top) if hash_c is not None and hash_q is not None
                   else ({}, {"checked": False}))
    t1 = time.time()
    S59 = pair_scores(desc, dev, qm, rm, rg, top, ks, list(seed), n_cands, excl)
    t2 = time.time()
    S60 = pmt_scores(model, desc, dev, valid, phase, qm, rm, rg, top, device, excl)
    t3 = time.time()
    out = {f"pm_k{k}": restricted_rect(S59[f"pm_k{k}"], top, n_cands) for k in ks}
    out["pmt"] = restricted_rect(S60, top, n_cands)
    for arm, M in out.items():
        if not np.isfinite(M).all():
            raise SystemExit(f"{arm}：分數不是有限值")
    info = {"candidates": n_cands, "questions": n_q, "candidate moves": int(lens_c.sum()),
            "question moves": int(lens_q.sum()), "actual move outside top 16 (candidate share)": round(outside, 5),
            **finfo, "same game left out": xinfo, "seconds": {"prepare": round(t1 - t0, 1), "e59": round(t2 - t1, 1),
                                                                "e60": round(t3 - t2, 1)}}
    return out, info


def pool_rows(canon: Path, p: str, sub: int):
    """上傳 run 的正規化測試檔：題目、候選（照編號排序）、每位候選的盤（遊戲編號順序），同 ``style_tilt_test``。"""
    from aicup_go.bench.layout import candidates_file, player_test_file
    from aicup_go.submit.formats import read_candidates, read_questions

    qs = read_questions(canon / player_test_file(p))
    cs = read_candidates(canon / candidates_file(p))
    cands = sorted({g.player_id for g in cs})
    if sub:
        qs, cands = qs[:sub], cands[:sub]
        keep = set(cands)
        cs = [g for g in cs if g.player_id in keep]
    by = {c: sorted((g for g in cs if g.player_id == c), key=lambda g: g.game_id) for c in cands}
    crow = [(g.sgf, g.color) for c in cands for g in by[c]]
    owner = np.repeat(np.arange(len(cands)), [len(by[c]) for c in cands])
    qrow = [(sg, col) for q in qs for sg, col in zip(q.sgfs, q.colors, strict=True)]
    qof = np.repeat(np.arange(len(qs)), [len(q.sgfs) for q in qs])
    return qs, cands, crow, owner, qrow, qof


def cmd_test_pm(a) -> int:
    import A0271_style_tilt_official as t71
    import A0304_position_match_trained as a04
    import torch
    from A0276_style_tilt_test import read_rows

    from aicup_go.common.repro import env_snapshot, git_state, require_hash_seed

    require_hash_seed()
    pools = tuple(x for x in POOLS if x in a.pools.split(","))
    if not pools or set(a.pools.split(",")) - set(POOLS):
        raise SystemExit(f"--pools {a.pools}")
    if a.top == "rand" and not a.sub:
        raise SystemExit("--top rand 只給 --sub 的煙霧測試")
    ks = tuple(int(x) for x in a.ks.split(","))
    out = resolve(a.out)
    out.mkdir(parents=True, exist_ok=False)
    t71.numerics()  # 讀棋：和 style_tilt_test、shared_pref_mlp test 同樣的確定性設定
    a04.numerics(a.threads)  # 計分：CPU 執行緒固定（torch 與 BLAS）
    device = torch.device("cpu")
    model, minfo = a04.load_model(a.model, device)
    canon = resolve(a.run) / "canon/player"
    tz = None if a.top == "rand" else np.load(resolve(a.top), allow_pickle=False)
    arms = [f"pm_k{k}" for k in ks] + ["pmt"]
    arrays: dict = {arm: {} for arm in arms}
    info: dict = {"script": "A0311_player_bundle.py test-pm", "run": a.run, "top": a.top,
                  "top sha256": None if tz is None else sha256_file(resolve(a.top)), "model": minfo, "ks": list(ks),
                  "lambda": a03.LAM, "seed": TEST_SEED, "threads": a.threads, "processes": a.processes, "sub": a.sub,
                  "reading": "style_tilt_test.read_rows：自家手、主幹最後一層、K 16，不寫快取", "git": git_state(ROOT),
                  "env": env_snapshot(), "pools": {}}
    for pi, p in enumerate(pools):
        t0 = time.time()
        qs, cands, crow, owner, qrow, qof = pool_rows(canon, p, a.sub)
        qids = [q.question_id for q in qs]
        if tz is not None:
            if [str(x) for x in tz[f"{p}__cands"]] != cands or [str(x) for x in tz[f"{p}__qids"]] != qids:
                raise SystemExit(f"{p}：名單的候選或題目順序和 {canon} 不同")
            top = np.asarray(tz[f"{p}__top"], np.int64)[:, :a.top_n]
        else:
            rng = np.random.default_rng([TEST_SEED, 99, pi])
            top = np.stack([rng.choice(len(cands), min(a.top_n, len(cands)), replace=False) for _ in qs])
        hash_c = [moves_hash(sg) for sg, _ in crow]
        hash_q = [moves_hash(sg) for sg, _ in qrow]
        gc, nc, sc = read_rows(crow, a.processes)
        gq, nq, sq = read_rows(qrow, a.processes)
        say(f"{p}：題目 {len(qs)}（{len(qrow)} 盤）、候選 {len(cands)}（{len(crow)} 盤）；讀 {sc + sq:.0f} 秒")
        mats, pinfo = score_pool(gc, owner, len(cands), gq, qof, len(qs), top, model, ks, device, hash_c, hash_q,
                                 (TEST_SEED, pi))
        del gc, gq
        for arm in arms:
            arrays[arm][f"{p}__scores"] = mats[arm]
            arrays[arm][f"{p}__cands"] = np.asarray(cands)
            arrays[arm][f"{p}__qids"] = np.asarray(qids)
        info["pools"][p] = {**pinfo, "candidate games without own move": int(nc), "question games without own move": int(nq),
                            "read seconds": round(sc + sq, 1), "seconds (pool)": round(time.time() - t0, 1)}
        say(f"{p}：好了（{time.time() - t0:.0f} 秒）；同一份棋譜：{pinfo['same game left out']}")
    sums = []
    for arm in arms:
        np.savez(out / f"{arm}.npz", **arrays[arm])
        sums.append(f"{sha256_file(out / f'{arm}.npz')}  {arm}.npz")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    write_json(out / "a0311_test.json", info)
    say(f"寫好 {out}（{len(arms)} 個矩陣檔）")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("test-top", help="variant 融合分數的正式題每題前 10 名（top10_test.npz）")
    t.add_argument("--variant", required=True, help="readout_fix_a variant 的資料夾（fused_scores.npz、variant.json）")
    t.add_argument("--out", required=True)
    t.add_argument("--pools", default="pub,priv")
    t.add_argument("--n", type=int, default=TOP_N)
    m = sub.add_parser("test-pm", help="參考局面比對（不訓練版與訓練版）的真題矩陣（GPU 讀棋、CPU 計分）")
    m.add_argument("--top", required=True, help="test-top 的 top10_test.npz；rand 只給 --sub 煙霧測試")
    m.add_argument("--model", required=True, help="訓練版的 model.pt（position_match_trained train）")
    m.add_argument("--out", required=True)
    m.add_argument("--run", default=RUN, help="上傳 run（canon/player 的正規化測試檔）")
    m.add_argument("--pools", default="pub,priv")
    m.add_argument("--ks", default=",".join(str(k) for k in TEST_KS))
    m.add_argument("--top-n", type=int, default=TOP_N)
    m.add_argument("--processes", type=int, default=8, help="讀棋的工作程序")
    m.add_argument("--threads", type=int, default=8, help="計分的 CPU 執行緒（固定才逐位相同）")
    m.add_argument("--sub", type=int, default=0, help="煙霧測試：每池只用前 N 題、前 N 位候選（不能拿去組版）")
    a = ap.parse_args(argv)
    return {"test-top": cmd_test_top, "test-pm": cmd_test_pm}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
