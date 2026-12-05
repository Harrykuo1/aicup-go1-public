"""maxsim 成員：題目每盤和候選「最像的那一盤」比，用上傳批次快取裡 17 個比對頭的盤向量，不讀棋、不訓練。

每個頭 h：題目盤 g 對候選 c 的分數＝c 的參考盤 r 裡 cos(v_h(g), v_h(r)) 的最大值；多盤題取各盤平均；每題在候選之間換成
z 分數；17 個頭平均。變形 ``cen``（和參考盤的平均向量比）、``top3``（最像 3 盤的平均）用 ``--arm`` 選。子指令：
``test-matrix``（正式題的矩陣，``official_check variant`` 的 ``matrices`` 格式；純 CPU、決定性）。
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

POOLS = ("pub", "priv")
ARMS = ("maxsim", "cen", "top3")
MAIN = "maxsim"
TOP = 3  # top3 臂：最像的幾盤
RUN = "runs/server4/20261119-162637_player-v2"  # 上傳批次的快取與 canon 檔（runs/20261119-162637_player-v2 的副本）
CACHE = f"{RUN}/kg/features.npz"
CANON = f"{RUN}/canon/player"
CACHE_SHA = "10b9e1d72de8ce2947146b034a3159ff9b21addbeb0c8f0396fdd2132930d54f"  # 上傳清單記的 features_sha256
DUP_Q = (0.5, 0.9, 0.99)  # 近乎重複的診斷：分位數
DUP_T = (0.8, 0.9, 0.95)  # 近乎重複的診斷：超過這些相似度的比例


def say(*x) -> None:
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def resolve(path: str | Path) -> Path:
    return Path(path) if Path(path).is_absolute() else ROOT / path


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def state() -> dict:
    from aicup_go.common.repro import git_state
    return git_state()


# ----- 快取與成員的算法 ------------------------------------------------------------------------------------------

def load_cache(path: str | Path, want_sha: str) -> dict:
    """kg_head cache 檔：每個頭的盤向量（float64，原樣）、鍵 → 列。``want_sha``＝"any" 時不核對 SHA-256（只給測試）。"""
    p = resolve(path)
    got = sha256(p)
    if want_sha != "any" and got != want_sha:
        from aicup_go.common.repro import sha_mismatch

        sha_mismatch(f"{p} 的 SHA-256 是 {got[:12]}…，不是 {want_sha[:12]}…")
    with np.load(p, allow_pickle=False) as z:
        names = [str(h) for h in z["head_names"]]
        shas = [str(h) for h in z["head_sha256"]]
        keys = [str(k) for k in z["keys"]]
        raw = [np.asarray(z[f"head_{i}"], dtype=np.float64) for i in range(len(names))]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"{p}：有重複的鍵")
    return {"path": str(path), "sha256": got, "names": names, "shas": shas, "index": {k: i for i, k in enumerate(keys)},
            "raw": raw, "games": len(keys)}


def unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if not (n > 0).all():
        raise SystemExit("有零向量")
    return x / n


def rows_of(cache: dict, jobs: list[tuple[str, str]], what: str) -> np.ndarray:
    """(sgf, color) → 快取的列（canon 檔的 SGF＋執色算鍵，``kg_lr.job_key``）；找不到就停。"""
    from aicup_go.player.kg_lr import job_key

    idx = [cache["index"].get(job_key(s, c)) for s, c in jobs]
    miss = sum(i is None for i in idx)
    if miss:
        raise SystemExit(f"{what}：{miss} 盤不在快取裡")
    return np.asarray(idx, dtype=np.int64)


def arm_scores(qv: np.ndarray, starts: np.ndarray, rv: np.ndarray, arm: str) -> np.ndarray:
    """一個頭。``qv`` (題目盤數, d) 單位向量，題目 i 的盤是 ``qv[starts[i]:starts[i+1]]``（連續）；``rv`` (C, G, d)
    每位候選 G 盤參考的單位向量 → (題數, C)：每盤對每位候選的分數（maxsim：G 盤裡餘弦最大的；top3：最大 3 個的平均；
    cen：對 G 盤平均向量（單位化）的餘弦），再取題目各盤的平均。"""
    c, g, d = rv.shape
    if arm == "cen":
        s = qv @ unit(rv.mean(axis=1)).T
    elif arm in ("maxsim", "top3"):
        cos = (qv @ rv.reshape(c * g, d).T).reshape(len(qv), c, g)
        s = cos.max(axis=2) if arm == "maxsim" else np.sort(cos, axis=2)[:, :, -TOP:].mean(axis=2)
    else:
        raise SystemExit(f"不認得的臂 {arm}")
    counts = np.diff(np.append(starts, len(qv)))
    return np.add.reduceat(s, starts, axis=0) / counts[:, None]


def member(qvs: list[np.ndarray], starts: np.ndarray, rvs: list[np.ndarray], arm: str
           ) -> tuple[np.ndarray, list[np.ndarray]]:
    """每個頭 ``arm_scores`` → 每題在候選之間 z 分數（``zscore_rows``）→ 各頭平均（給定的頭順序）。
    回傳 (成員矩陣, 每個頭的原始分數)。BLAS 限一條執行緒（同一台機器重跑逐位相同）。"""
    from threadpoolctl import threadpool_limits

    from aicup_go.player.fusion import zscore_rows

    with threadpool_limits(limits=1):
        raw = [arm_scores(q, starts, r, arm) for q, r in zip(qvs, rvs)]
    tot = np.zeros_like(raw[0])
    for s in raw:
        tot = tot + zscore_rows(s)
    return tot / len(raw), raw


def pool_vectors(cache: dict, rows: list[list]) -> list[np.ndarray]:
    """每個頭：候選 × 盤（給定順序）的單位向量 (C, G, d)。"""
    jobs = [(g.sgf, g.color) for r in rows for g in r]
    n_g = {len(r) for r in rows}
    if len(n_g) != 1:
        raise SystemExit(f"候選的盤數不一樣（{sorted(n_g)}）")
    idx = rows_of(cache, jobs, "候選盤")
    g = n_g.pop()
    return [unit(h[idx]).reshape(len(rows), g, -1) for h in cache["raw"]]


def best_match(raw: list[np.ndarray]) -> np.ndarray:
    """每題：17 個頭的原始 maxsim 平均後，對所有候選取最大（「題目最像的那位候選的最像那盤」的相似度）。"""
    return (sum(raw) / len(raw)).max(axis=1)


def dup_stats(x: np.ndarray) -> dict:
    return {"questions": len(x), "quantiles": {str(q): round(float(np.quantile(x, q)), 4) for q in DUP_Q},
            "share above": {str(t): round(float((x > t).mean()), 4) for t in DUP_T}}


# ----- test-matrix：正式題的矩陣 -------------------------------------------------------------------------------

def cmd_test_matrix(a) -> int:
    from aicup_go.bench.layout import candidates_file, player_test_file
    from aicup_go.common.repro import env_snapshot, require_hash_seed
    from aicup_go.submit.formats import read_candidates, read_questions

    require_hash_seed()
    t0 = time.time()
    cache = load_cache(a.cache, a.cache_sha)
    canon = resolve(a.canon)
    arrays: dict = {}
    info: dict = {"a0325": "test-matrix", "arm": a.arm, "cache": a.cache, "cache sha256": cache["sha256"],
                  "heads": cache["names"], "head sha256": cache["shas"], "canon": a.canon, "canon sha256": {},
                  "state": state(), "env": env_snapshot(), "pools": {}}
    for p in POOLS:
        qf, cf = canon / player_test_file(p), canon / candidates_file(p)
        info["canon sha256"][p] = {"questions": sha256(qf), "candidates": sha256(cf)}
        qs, cs = read_questions(qf), read_candidates(cf)
        cands = sorted({g.player_id for g in cs})  # official_check variant 的候選順序
        by = defaultdict(list)
        for g in cs:
            by[g.player_id].append(g)
        rv = pool_vectors(cache, [sorted(by[c], key=lambda g: g.game_id) for c in cands])
        qi = rows_of(cache, [(s, c) for q in qs for s, c in zip(q.sgfs, q.colors)], f"{p} 題目盤")
        counts = np.array([len(q.sgfs) for q in qs])
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        mat, raw = member([unit(h[qi]) for h in cache["raw"]], starts, rv, a.arm)
        if mat.shape != (len(qs), len(cands)) or not np.isfinite(mat).all():
            raise SystemExit(f"{p}：矩陣形狀或數值不對")
        arrays[f"{p}__scores"] = mat
        arrays[f"{p}__cands"] = np.asarray(cands)
        arrays[f"{p}__qids"] = np.asarray([q.question_id for q in qs])  # 題目照檔案順序
        info["pools"][p] = {"questions": len(qs), "candidates": len(cands), "games a candidate": rv[0].shape[1],
                            "question games": {str(k): int((counts == k).sum()) for k in sorted(set(counts.tolist()))}}
        if a.arm == MAIN:
            info["pools"][p]["near-duplicate check, 1-game questions (report only)"] = dup_stats(best_match(raw)[counts == 1])
    out = resolve(a.out)
    out.mkdir(parents=True, exist_ok=False)
    name = f"{a.arm}_test.npz"
    np.savez(out / name, **arrays)
    sums = {name: sha256(out / name)}
    (out / "SHA256SUMS").write_text("".join(f"{h}  {f}\n" for f, h in sums.items()), encoding="utf-8")
    ok = True
    if a.compare:  # 和前一次逐位比（陣列內容；zip 的位元組會因時間戳不同）
        with np.load(resolve(a.compare) / name) as x, np.load(out / name) as y:
            ok = sorted(x.files) == sorted(y.files) and all(np.array_equal(x[k], y[k]) for k in x.files)
        info["compare"] = {"with": str(a.compare), "arrays equal": ok}
        say(f"和 {a.compare} 比：{'逐位相同' if ok else '不同'}")
    info["seconds"] = round(time.time() - t0)
    write_json(out / "a0325_test.json", info)
    say(f"寫好 {out / name}（{sums[name][:12]}…，{info['seconds']} 秒）")
    return 0 if ok else 4


# ----- main --------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def cache_args(x, sha: bool = True) -> None:
        x.add_argument("--cache", default=CACHE, help="上傳批次的 kg_head cache 檔")
        if sha:
            x.add_argument("--cache-sha", default=CACHE_SHA, help="要等於這個 SHA-256（any＝不核對，只給測試）")
        x.add_argument("--canon", default=CANON, help="上傳批次的 canon/player")

    tm = sub.add_parser("test-matrix")
    cache_args(tm)
    tm.add_argument("--arm", default=MAIN, choices=ARMS)
    tm.add_argument("--compare", default="", help="前一次 test-matrix 的資料夾（逐位比）")
    tm.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"test-matrix": cmd_test_matrix}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
