"""參考局面比對成員：題目的每一手，在候選參考棋裡找局面相似的手，比較兩者偏離一般人（π）的方向是否一致。

讀 tilt 成員的讀棋快取（每手 π 前 16 名空點 ∪ 實下點共 17 格的特徵）。每一手（每池各自）：偏離 d＝實下點特徵 − Σ p·特徵，
減池平均 μ、乘 (F + λI)^(−1/2)（F＝每手 17 格共變異的平均，λ＝0.3）；局面描述＝前 16 名空點依 π 加權的平均特徵
（減池平均、長度 1），相似度＝餘弦。每題只對底（pkg13 融合＋fix A＋tilt，s-norm 後）的前 10 名打分：pm_k{K}＝每手取
局面最像的 K 手參考、依餘弦加權的一致程度，各手相加；rnd_k{K}、glob 為對照。子指令：``top``（前 10 名名單
``top10.npz``）、``score``（讀快取＋名單 → 每臂一個 ``{pool}_{split}`` 矩陣檔）、``merge``（合併各池分開算的資料夾）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

from A0259_official_check import (
    POOLS,
    official_id,
    ranks_of,
    read_test_games,
    setup_pools,
    split_names,
    task_score,
)

KS = (4, 8, 16, 32, 64)  # 每手取幾個最像的參考手（在偶數半挑）
TOP_N = 10  # 每題只排底的前幾名
LAM = 0.3  # 一致程度的度量 (F + λI)⁻¹ 的 λ（tilt 的 λ）
SEED = 20261122  # 隨機局面對照的種子
TOP16 = 16  # tilt 的 K：前 16 名空點；第 17 格＝另補的實下點
BLOCK = 2048  # 一次算幾手題目（只影響記憶體）
FOLDS, KGAMES, NSPLITS = list(range(10)), [1, 2, 3, 5], 3
PKG = "runs/server4/20261120-094830_a0259/logo"
TILT = "runs/server1/20261121-070639_a0271/tilt.npz"
TEST_DIR = "data/raw/test/20261108/player"
TILT_WEIGHT = 6.0


def say(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def arms_of(ks) -> list[str]:
    return [f"pm_k{k}" for k in ks] + [f"rnd_k{k}" for k in ks] + ["glob"]


def resolve(path: str) -> Path:
    return Path(path) if Path(path).is_absolute() else ROOT / path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


# ---- 每一手：局面描述與偏離 ------------------------------------------------------------------------

def softmax_masked(lp: np.ndarray, ok: np.ndarray) -> np.ndarray:
    z = np.where(ok, lp, -np.inf).astype(np.float64)
    m = z.max(axis=1, keepdims=True)
    e = np.where(ok, np.exp(z - np.where(np.isfinite(m), m, 0.0)), 0.0)
    s = e.sum(axis=1, keepdims=True)
    return e / np.where(s > 0, s, 1.0)


def move_arrays(sx, sl, so, sa, mu, sd, chunk: int = 4096):
    """每一手在 tilt 的標準化空間 ((x − mu)/sd) 裡的局面描述 (手數, 384) 與偏離 (手數, 384)（float32），
    Σ_t Cov_p(X_t)（384 × 384），實下點那格有效與否 (手數,)。"""
    n, _, dim = sx.shape
    desc = np.empty((n, dim), np.float32)
    dev = np.empty((n, dim), np.float32)
    fisher = np.zeros((dim, dim))
    valid = np.zeros(n, bool)
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        X = (np.asarray(sx[lo:hi], np.float32) - mu) / sd
        ok = np.asarray(so[lo:hi], bool)
        act = np.asarray(sa[lo:hi], np.int64)
        r = np.arange(hi - lo)
        p = softmax_masked(sl[lo:hi], ok).astype(np.float32)
        e = np.einsum("ms,msd->md", p, X)
        valid[lo:hi] = ok[r, act]
        dev[lo:hi] = np.where(valid[lo:hi, None], X[r, act] - e, 0.0)
        p16 = softmax_masked(sl[lo:hi, :TOP16], ok[:, :TOP16]).astype(np.float32)
        desc[lo:hi] = np.einsum("ms,msd->md", p16, X[:, :TOP16])
        Y = (np.sqrt(p)[:, :, None] * (X - e[:, None, :])).reshape(-1, dim)
        fisher += (Y.T @ Y).astype(np.float64)
    return desc, dev, fisher, valid


def finish_arrays(desc, dev, fisher, valid, lam: float = LAM, metric: str = "mahal", chunk: int = 65536):
    """（就地）局面描述減平均、長度 1；偏離減平均 μ 再乘 (F/手數 + λI)^(−1/2)（plain：不乘）。"""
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
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        x = desc[lo:hi] - mu_e.astype(np.float32)
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        desc[lo:hi] = np.where(norm > 0, x / np.where(norm > 0, norm, 1.0), 0.0)
        y = (dev[lo:hi] - mu_d.astype(np.float32)) @ W
        dev[lo:hi] = np.where(valid[lo:hi, None], y, 0.0)
    fev = np.linalg.eigvalsh(F)
    return {"metric": metric, "lambda": lam, "moves": n, "actual slot invalid": int((~valid).sum()),
            "F eigenvalues (min, median, max)": [float(fev[0]), float(np.median(fev)), float(fev[-1])],
            "mean deviation norm (before whitening)": float(np.linalg.norm(mu_d))}


# ---- 每組題 ---------------------------------------------------------------------------------------

def split_layout(n: int, q: np.ndarray, off: np.ndarray):
    """題目的手（每列 i：候選 i 在 q[i] 的盤）、參考的手與它們屬於哪一盤（每位候選 j：j 不是題目的盤）。"""
    gidx = np.arange(n * 10).reshape(n, 10)
    qmask = np.zeros((n, 10), bool)
    qmask[np.arange(n)[:, None], q] = True
    lens = np.diff(off)

    def moves(games: np.ndarray) -> np.ndarray:
        if len(games) == 0:
            return np.zeros(0, np.int64)
        return np.concatenate([np.arange(off[g], off[g + 1]) for g in games])

    qm = [moves(gidx[i][qmask[i]]) for i in range(n)]
    rm, rg = [], []
    for j in range(n):
        g = gidx[j][~qmask[j]]
        rm.append(moves(g))
        rg.append(np.repeat(g, lens[g]))
    return qm, rm, rg


def move_scores(dq, eq, dr, er, rgame, ks, rng):
    """題目幾手 × 一位候選的參考手：每個臂每一手的一致程度 (臂 → (手數,))，與診斷的加總。"""
    m, r = len(dq), len(dr)
    arms = arms_of(ks)
    if m == 0 or r == 0:
        return {a: np.zeros(m) for a in arms}, None
    sim = eq @ er.T
    al = dq @ dr.T
    kk = min(max(ks), r)
    every = np.broadcast_to(np.arange(r), (m, r))
    part = np.argpartition(-sim, kk - 1, axis=1)[:, :kk] if kk < r else every
    ps = np.take_along_axis(sim, part, axis=1)
    idx = np.take_along_axis(part, np.lexsort((part, -ps), axis=1), axis=1)  # 餘弦由大到小，同分取編號小的
    ws = np.take_along_axis(sim, idx, axis=1).astype(np.float64)
    wa = np.take_along_axis(al, idx, axis=1).astype(np.float64)
    keys = rng.random((m, r))
    partr = np.argpartition(keys, kk - 1, axis=1)[:, :kk] if kk < r else every
    idxr = np.take_along_axis(partr, np.argsort(np.take_along_axis(keys, partr, axis=1), axis=1), axis=1)
    war = np.take_along_axis(al, idxr, axis=1).astype(np.float64)
    out, dg = {}, {"moves": m, "cos 1st": float(ws[:, 0].sum())}
    for k in ks:
        kq = min(k, r)
        w = np.clip(ws[:, :kq], 0.0, None)
        a = wa[:, :kq]
        den = w.sum(axis=1)
        out[f"pm_k{k}"] = np.where(den > 0, (w * a).sum(axis=1) / np.where(den > 0, den, 1.0), a.mean(axis=1))
        out[f"rnd_k{k}"] = war[:, :kq].mean(axis=1)
        gs = np.sort(rgame[idx[:, :kq]], axis=1)
        dg[f"cos k{k}"] = float(ws[:, kq - 1].sum())
        dg[f"distinct games k{k}"] = float(((np.diff(gs, axis=1) != 0).sum(axis=1) + 1).sum())
        dg[f"zero weight k{k}"] = float((den <= 0).sum())
    out["glob"] = dq.astype(np.float64) @ dr.mean(axis=0, dtype=np.float64)
    return out, dg


def split_scores(desc, dev, qm, rm, rg, top: np.ndarray, ks, seed: list[int]):
    """一組題：每列 i 對 top[i] 那幾位候選的分數 (臂 → (n, len(top[i])))，與診斷（每手平均）。"""
    n, T = top.shape
    arms = arms_of(ks)
    S = {a: np.zeros((n, T)) for a in arms}
    rows_of: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for i in range(n):
        for c, j in enumerate(top[i]):
            rows_of[int(j)].append((i, c))
    tot: dict[str, float] = {}
    for j in range(n):
        pairs = rows_of[j]
        if not pairs or len(rm[j]) == 0:
            continue
        er, dr = desc[rm[j]], dev[rm[j]]
        Q = np.concatenate([qm[i] for i, _ in pairs])
        lab = np.repeat(np.arange(len(pairs)), [len(qm[i]) for i, _ in pairs])
        rng = np.random.default_rng([*seed, j])
        acc = {a: np.zeros(len(pairs)) for a in arms}
        for lo in range(0, len(Q), BLOCK):
            qb = Q[lo:lo + BLOCK]
            sc, dg = move_scores(dev[qb], desc[qb], dr, er, rg[j], ks, rng)
            for a in arms:
                acc[a] += np.bincount(lab[lo:lo + BLOCK], weights=sc[a], minlength=len(pairs))
            for k, v in (dg or {}).items():
                tot[k] = tot.get(k, 0.0) + v
        ii = np.array([i for i, _ in pairs])
        cc = np.array([c for _, c in pairs])
        for a in arms:
            S[a][ii, cc] = acc[a]
    nm = max(tot.get("moves", 0.0), 1.0)
    diag = {"query moves x candidates": int(tot.get("moves", 0)),
            **{k: round(v / nm, 4) for k, v in tot.items() if k != "moves"}}
    return S, diag


def restricted(S: np.ndarray, top: np.ndarray) -> np.ndarray:
    """(n, T) 分數 → (n, n) 矩陣：top[i] 那幾欄放分數，其他欄＝該列 T 個分數的最小值。"""
    n = len(top)
    M = np.repeat(S.min(axis=1)[:, None], n, axis=1)
    M[np.arange(n)[:, None], top] = S
    return M.astype(np.float32)


def top_from_matrix(M: np.ndarray, n_top: int) -> np.ndarray:
    """每列分數最高的 n_top 位（同分取編號小的，同 ``official_check.ranks_of``）。"""
    return np.argsort(-np.asarray(M, np.float64), axis=1, kind="stable")[:, :n_top].astype(np.int64)


# ---- 底（pkg13 融合＋fix A＋tilt）--------------------------------------------------------------------

def base_parts(pkg: str, tilt_path: str, test_dir: str):
    """底每池每組題的零件：pkg13 成員與 tilt 的 z 分數矩陣、份量、fix A 的兩項（centred、dm）、s-norm 的 k。"""
    from A0259_official_check import load_pkg
    from A0262_readout_fix_a import fix_terms, logo_groups, logo_inputs

    from aicup_go.player.fusion import zscore_rows

    info, meta, files = load_pkg(resolve(pkg))
    w0 = {n: float(v) for n, v in info["weights"].items() if n in files and v}
    tilt = np.load(resolve(tilt_path))
    try:
        for p in POOLS:
            white, hd, _ = logo_inputs(meta, p, resolve(test_dir))
            splits = sorted(k.split("_", 2)[2] for k in meta if re.fullmatch(rf"hash_{p}_(k\d+[fs]\d+)", k))
            for s in splits:
                key = f"{p}_{s}"
                if str(tilt[f"hash_{key}"]) != str(meta[f"hash_{key}"]):
                    raise SystemExit(f"{key}：折衷版矩陣的切法雜湊和整包不同")
                z = {m: zscore_rows(files[m][key].astype(np.float64)) for m in w0}
                z["+tilt"] = zscore_rows(tilt[key].astype(np.float64))
                queries, refs = logo_groups(white, hd, np.asarray(meta[f"q_{key}"]))
                centred, dm, _ = fix_terms(queries, refs)
                yield {"pool": p, "split": s, "z": z, "w0": w0, "centred": centred, "dm": dm, "k": int(info["k"]),
                       "meta": meta, "tilt": tilt[key]}
    finally:
        for f in files.values():
            f.close()


def fused(part: dict, tilt_weight: float, new: np.ndarray | None = None, weight: float = 0.0) -> np.ndarray:
    """底的最後分數（融合 → fix A → s-norm）；new＝加進去的成員矩陣（逐列標準化後乘 weight）。"""
    from A0259_official_check import fuse_matrix
    from A0262_readout_fix_a import FIX, apply_fix, scored

    from aicup_go.player.fusion import zscore_rows

    z, w = part["z"], {**part["w0"], "+tilt": tilt_weight}
    if new is not None:
        z, w = {**z, "+new": zscore_rows(np.asarray(new, np.float64))}, {**w, "+new": weight}
    f = fuse_matrix(z, w, None)
    f, _ = apply_fix(f, part["centred"], part["dm"], FIX["s_coef"], FIX["dm_coef"])
    return scored(f, np.arange(len(f)), part["k"])[0]


def official_halves(task: dict[str, np.ndarray]) -> dict:
    """每組題每位候選的分數 → 官方計分公式換算（每種盤數先平均，(k1＋k2＋k3＋k5)/8）的偶數半、奇數半與全部。"""
    by = {k: np.stack([v for s, v in task.items() if s.startswith(f"k{k}")]).mean(axis=0) for k in KGAMES}
    lb = sum(by.values()) / 8
    n = len(lb)
    even, odd = np.arange(n) % 2 == 0, np.arange(n) % 2 == 1
    return {"even": float(lb[even].mean()), "odd": float(lb[odd].mean()), "all": float(lb.mean())}


def cmd_top(a) -> int:
    from aicup_go.common.repro import require_hash_seed

    require_hash_seed()
    out = resolve(a.out)
    out.mkdir(parents=True, exist_ok=False)
    tops: dict = {}
    t10: dict = {}
    rep: dict = {"pkg": a.pkg, "tilt": a.tilt, "tilt weight": a.tilt_weight, "n": a.n, "pools": {}}
    task: dict = {p: {} for p in POOLS}
    cover: dict = {p: {} for p in POOLS}
    for part in base_parts(a.pkg, a.tilt, a.test_dir):
        p, s, meta = part["pool"], part["split"], part["meta"]
        key = f"{p}_{s}"
        sc = fused(part, a.tilt_weight)
        top = top_from_matrix(sc, a.n)
        t = np.arange(len(sc))
        task[p][s] = task_score(ranks_of(sc, t))  # 底的官方計分公式換算（核對用）
        cover[p][s] = float((top == t[:, None]).any(axis=1).mean())
        tops[f"top_{key}"] = top.astype(np.int32)
        tops[f"hash_{key}"] = t10[f"hash_{key}"] = np.asarray(meta[f"hash_{key}"])
        t10[key] = restricted(np.take_along_axis(part["tilt"].astype(np.float64), top, axis=1), top)
        for d in (tops, t10):
            d[f"cands_{p}"] = np.asarray(meta[f"cands_{p}"])
            d[f"pool_hash_{p}"] = np.asarray(meta[f"pool_hash_{p}"])
        say(f"{key}：前 {a.n} 名涵蓋真主人 {cover[p][s]:.4f}")
    for p in POOLS:
        rep["pools"][p] = {"base official-formula score (check value)": official_halves(task[p]),
                           "owner in top n (report only)": {
                               f"k{k}": round(float(np.mean([v for s, v in cover[p].items() if s.startswith(f"k{k}")])), 5)
                               for k in KGAMES}}
    tops["info"] = np.asarray(json.dumps({k: v for k, v in rep.items() if k != "pools"}, ensure_ascii=False))
    np.savez(out / "top10.npz", **tops)
    np.savez_compressed(out / "tilt10.npz", **t10)
    sums = [f"{sha256_file(out / f)}  {f}" for f in ("top10.npz", "tilt10.npz")]
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    (out / "top.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    say(f"寫好 {out}：" + "；".join(f"{p} 底偶數半 {rep['pools'][p]['base official-formula score (check value)']['even']!r}"
                                  for p in POOLS))
    return 0


# ---- score -----------------------------------------------------------------------------------------

_G: dict = {}


def _split_job(s: str):
    t0 = time.time()
    g = _G
    qm, rm, rg = split_layout(g["n"], g["q"][s], g["off"])
    S, diag = split_scores(g["desc"], g["dev"], qm, rm, rg, g["top"][s], g["ks"],
                           [SEED, g["pool index"], g["splits"].index(s)])
    return s, S, diag, time.time() - t0


def load_tops(path: str, n_top: int, pools, splits, st) -> tuple[dict, dict]:
    """(池, 組題) → 每列的前 n_top 名。檔案有 `top_{p}_{s}`（`top` 子指令）就照用，否則從 `{p}_{s}` 矩陣取前 n_top；
    `rand`（只給 --sub 的煙霧測試）＝每列隨機 n_top 位。切法雜湊與候選順序要和這裡讀到的候選檔相同。"""
    out: dict = {}
    if path == "rand":
        for pi, p in enumerate(pools):
            n = len(st["order"][p][0])
            for si, s in enumerate(splits):
                rng = np.random.default_rng([SEED, 99, pi, si])
                out[(p, s)] = np.stack([rng.choice(n, min(n_top, n), replace=False) for _ in range(n)])
        return out, {"top": "rand (smoke only)"}
    f = resolve(path)
    with np.load(f, allow_pickle=False) as z:
        for p in pools:
            cands = [official_id(c) for c in st["order"][p][0]]
            if f"cands_{p}" in z.files and [str(x) for x in z[f"cands_{p}"]] != cands:
                raise SystemExit(f"{f}：{p} 的候選順序和候選檔不同")
            for s in splits:
                key = f"{p}_{s}"
                if str(z[f"hash_{key}"]) != st["hash"][(p, s)]:
                    raise SystemExit(f"{f}：{key} 的切法雜湊和這裡的候選檔不同")
                top = z[f"top_{key}"][:, :n_top] if f"top_{key}" in z.files else top_from_matrix(z[key], n_top)
                if top.shape != (len(cands), min(n_top, len(cands))):
                    raise SystemExit(f"{f}：{key} 名單形狀 {top.shape}")
                out[(p, s)] = np.asarray(top, np.int64)
    return out, {"top": str(path), "top sha256": sha256_file(f), "top n": n_top}


def load_cache(cache_dir: str, pool: str, meta: dict):
    """``style_tilt_official.save_cache`` 的格式；設定（.json）要和預期相同。回傳各陣列、每盤起點、檔案雜湊。"""
    path = resolve(cache_dir) / f"{pool}.npz"
    got = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if got != meta:
        raise SystemExit(f"快取 {path} 的設定不同：{got} ≠ {meta}")
    with np.load(path, allow_pickle=False) as z:
        arr = {k: z[k] for k in ("lens", "sx", "sl", "so", "sa")}
    off = np.concatenate([[0], np.cumsum(arr["lens"])]).astype(np.int64)
    if off[-1] != len(arr["sa"]) or arr["sx"].shape[1:] != (TOP16 + 1, 384):
        raise SystemExit(f"快取 {path} 的形狀不對")
    return arr, off, sha256_file(path)


def cmd_score(a) -> int:
    import multiprocessing

    import A0271_style_tilt_official as t71

    from aicup_go.common.repro import require_hash_seed

    require_hash_seed()
    pools = tuple(x for x in POOLS if x in a.pools.split(","))
    if not pools or set(a.pools.split(",")) - set(POOLS):
        raise SystemExit(f"--pools {a.pools}")
    if a.top == "rand" and not a.sub:
        raise SystemExit("--top rand 只給 --sub 的煙霧測試")
    ks = tuple(int(x) for x in a.ks.split(","))
    out = resolve(a.out)
    out.mkdir(parents=True, exist_ok=False)
    full = read_test_games(resolve(a.test_dir))
    splits = split_names(FOLDS, KGAMES, NSPLITS)
    if a.sub:  # 同 style_tilt_official 的 --sub：每池只用照編號排序的前 N 位候選
        keep = {p: set(sorted({g.player_id for g in full[p]})[:a.sub]) for p in POOLS}
        full = {p: [g for g in full[p] if g.player_id in keep[p]] for p in POOLS}
    st = setup_pools({p: full[p] for p in POOLS}, splits)
    tops, tinfo = load_tops(a.top, a.top_n, pools, splits, st)
    arms = arms_of(ks)
    files: dict = {arm: {} for arm in arms}
    info: dict = {"script": "A0303_position_match.py", "ks": list(ks), "top n": a.top_n, "lambda": a.lam, "metric": a.metric,
                  "seed": SEED, "block": BLOCK, "cache": a.cache_dir, "sub": a.sub, "proc": a.proc, **tinfo,
                  "pools": {}}
    for p in pools:
        t_pool = time.time()
        cands, _ = st["order"][p]
        n = len(cands)
        cmeta = {"script": "A0271", "test dir": a.test_dir, "pool": p, "sub": a.sub, "K": TOP16, "side": "own",
                 "layer": "trunkfinal", "ranks": False, "games": n * 10}
        arr, off, csha = load_cache(a.cache_dir, p, cmeta)
        say(f"{p}：讀快取 {len(arr['lens'])} 盤、{off[-1]} 手（{time.time() - t_pool:.0f} 秒）")
        views = [{"sx": arr["sx"][off[g]:off[g + 1]], "so": arr["so"][off[g]:off[g + 1]]} for g in range(n * 10)]
        mu, sd, _ = t71.pool_stats(views, "raw384")  # 和 tilt 同一套標準化（該池全部候選點）
        del views
        desc, dev, fisher, valid = move_arrays(arr["sx"], arr["sl"], arr["so"], arr["sa"], mu, sd)
        outside = float(np.asarray(arr["so"][:, TOP16]).mean())
        del arr
        finfo = finish_arrays(desc, dev, fisher, valid, a.lam, a.metric)
        say(f"{p}：每手的描述與偏離好了（{time.time() - t_pool:.0f} 秒）；{finfo}")
        _G.clear()
        _G.update({"desc": desc, "dev": dev, "off": off, "n": n, "ks": ks, "splits": splits,
                   "pool index": POOLS.index(p), "q": {s: np.asarray(st["q"][(p, s)]) for s in splits},
                   "top": {s: tops[(p, s)] for s in splits}})
        res, secs, diags = {}, {}, {}
        if a.proc <= 1:
            it = map(_split_job, splits)
            for s, S, diag, sec in it:
                res[s], diags[s], secs[s] = S, diag, round(sec, 1)
                say(f"{p} {s}：{sec:.0f} 秒；{diag}")
        else:
            with multiprocessing.get_context("fork").Pool(a.proc) as pool:
                for s, S, diag, sec in pool.imap_unordered(_split_job, splits):
                    res[s], diags[s], secs[s] = S, diag, round(sec, 1)
                    say(f"{p} {s}：{sec:.0f} 秒；{diag}")
        for s in splits:
            for arm in arms:
                files[arm][f"{p}_{s}"] = restricted(res[s][arm], tops[(p, s)])
                files[arm][f"hash_{p}_{s}"] = np.asarray(st["hash"][(p, s)])
        for arm in arms:
            files[arm][f"cands_{p}"] = np.asarray([official_id(c) for c in cands])
            files[arm][f"pool_hash_{p}"] = np.asarray(st["pool hash"][p])
        info["pools"][p] = {"candidates": n, "cache sha256": csha, "actual move outside top 16 (share)": round(outside, 5),
                            **finfo, "seconds per split": secs, "diagnostics per split": diags,
                            "seconds (pool)": round(time.time() - t_pool, 1)}
        del desc, dev
        _G.clear()
    sums = []
    for arm in arms:
        np.savez_compressed(out / f"{arm}.npz", **files[arm])
        sums.append(f"{sha256_file(out / f'{arm}.npz')}  {arm}.npz")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    (out / "a0303.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    say(f"寫好 {out}（{len(arms)} 個矩陣檔）")
    return 0


def cmd_merge(a) -> int:
    """各池分開算的資料夾合成一份（每個臂一個檔；鍵不能重複；兩池都要有）。"""
    out = resolve(a.out)
    out.mkdir(parents=True, exist_ok=False)
    dirs = [resolve(d) for d in a.dirs]
    names = sorted(f.name for f in dirs[0].glob("*.npz"))
    sums, infos = [], {}
    for name in names:
        arrays: dict = {}
        for d in dirs:
            with np.load(d / name, allow_pickle=False) as z:
                for k in z.files:
                    if k in arrays:
                        raise SystemExit(f"{name}：鍵 {k} 重複")
                    arrays[k] = z[k]
        have = sorted({k.split("_")[1] for k in arrays if k.startswith("cands_")})
        if have != sorted(POOLS):
            raise SystemExit(f"{name}：合併後的池 {have}")
        np.savez_compressed(out / name, **arrays)
        sums.append(f"{sha256_file(out / name)}  {name}")
    for d in dirs:
        f = d / "a0303.json"
        infos[str(d)] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    (out / "a0303.json").write_text(json.dumps({"merged from": infos}, indent=1, ensure_ascii=False) + "\n",
                                    encoding="utf-8")
    say(f"合併 {len(dirs)} 份 → {out}（{len(names)} 個檔）")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("top", help="底（tilt 份量 --tilt-weight）每題的前 n 名與健檢矩陣 tilt10")
    t.add_argument("--pkg", default=PKG)
    t.add_argument("--tilt", default=TILT)
    t.add_argument("--tilt-weight", type=float, default=TILT_WEIGHT)
    t.add_argument("--n", type=int, default=TOP_N)
    t.add_argument("--test-dir", default=TEST_DIR)
    t.add_argument("--out", required=True)
    s = sub.add_parser("score", help="讀快取，每臂一個矩陣檔")
    s.add_argument("--cache-dir", required=True)
    s.add_argument("--top", required=True, help="top10.npz（top 子指令）、或任何同格式的矩陣檔（取每列前 --top-n）、或 rand")
    s.add_argument("--top-n", type=int, default=TOP_N)
    s.add_argument("--pools", default="pub,priv")
    s.add_argument("--ks", default=",".join(str(k) for k in KS))
    s.add_argument("--lam", type=float, default=LAM)
    s.add_argument("--metric", choices=("mahal", "plain"), default="mahal")
    s.add_argument("--proc", type=int, default=1, help="同時算幾組題（fork 的工作程序；1＝不開）")
    s.add_argument("--sub", type=int, default=0, help="煙霧測試：每池只用前 N 位候選（快取也要是同樣 --sub 存的）")
    s.add_argument("--test-dir", default=TEST_DIR)
    s.add_argument("--out", required=True)
    m = sub.add_parser("merge")
    m.add_argument("dirs", nargs="+")
    m.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"top": cmd_top, "score": cmd_score, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
