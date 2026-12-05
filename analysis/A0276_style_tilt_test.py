"""tilt 成員在正式題上的分數矩陣（每位候選一個走子偏好方向），給組版當外加成員。

讀上傳 run 的正規化測試檔（``<run>/canon/player``），候選（照編號排序）與題目的順序同上傳流程。每池各自算：特徵的
平均與標準差（降維版的主成分）只用該池自己的候選棋，版本與 λ 每池各自指定。每位候選用自己全部 10 盤擬合 u_c；
每題各盤在每位候選模型下的對數概似相加，得（題數 × 候選數）。輸出 ``<out>/tilt_test.npz``（``<pool>__scores``、
``<pool>__cands``、``<pool>__qids``，即 ``official_check variant`` 設定裡 ``matrices`` 讀的格式）、``SHA256SUMS``、
``a0276.json``；``--merge`` 把各池分開算的結果合成一份。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import A0269_style_tilt_pilot as tp
import A0278_tilt_variants as tv
from A0271_style_tilt_official import (
    CAND_CHUNK,
    LAM,
    VAR_CAND_CHUNK,
    VAR_Q_CHUNK,
    chunked_score,
    empty_game,
    empty_game_ranks,
    load_cache,
    numerics,
    pool_stats,
    read_rows_tilt,
    save_cache,
    say,
)

POOLS = ("pub", "priv")


def read_rows(rows: list[tuple[str, str]], processes: int, ranks: bool = False, side: str = "own",
              layer: str = "trunkfinal", cache: Path | None = None, meta: dict | None = None
              ) -> tuple[list[dict], int, float]:
    """``ranks``：多跑八個段位設定。``side``／``layer``：讀對手那一方、特徵取哪一層。
    ``cache``：有就讀快取（設定要相同），沒有就讀完存起來。"""
    t0 = time.time()
    if cache is not None and cache.exists():
        games = load_cache(cache, meta)
        return games, sum(len(g["sa"]) == 0 for g in games), time.time() - t0
    raw, sec = read_rows_tilt(rows, processes, ranks, side, layer)
    none = sum(g is None for g in raw)
    games = [g if g is not None else (empty_game_ranks() if ranks else empty_game()) for g in raw]
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        save_cache(cache, games, meta)
    return games, none, sec


def merge(files: list[str], out_dir: str) -> int:
    """各池分開算的 tilt_test.npz 合成一份（池不能重複；鍵與內容原樣）。"""
    out = ROOT / out_dir if not Path(out_dir).is_absolute() else Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    arrays: dict = {}
    src: dict = {}
    for f in files:
        z = np.load(f)
        for k in z.files:
            if k in arrays:
                raise SystemExit(f"{k} 在兩個檔案裡都有")
            arrays[k] = z[k]
        info_f = Path(f).parent / "a0276.json"
        src[f] = {"sha256": hashlib.sha256(Path(f).read_bytes()).hexdigest(),
                  "a0276": json.loads(info_f.read_text(encoding="utf-8")) if info_f.exists() else None}
    if sorted({k.split("__")[0] for k in arrays}) != sorted(POOLS):
        raise SystemExit(f"合併後的池不對：{sorted({k.split('__')[0] for k in arrays})}")
    np.savez(out / "tilt_test.npz", **arrays)
    h = hashlib.sha256((out / "tilt_test.npz").read_bytes()).hexdigest()
    (out / "SHA256SUMS").write_text(f"{h}  tilt_test.npz\n", encoding="utf-8")
    (out / "a0276.json").write_text(json.dumps({"merged from": src}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    say(f"合併好 {out}/tilt_test.npz（{h[:12]}…）")
    return 0


def main(argv=None) -> int:
    from aicup_go.bench.layout import candidates_file, player_test_file
    from aicup_go.common.repro import require_hash_seed
    from aicup_go.submit.formats import read_candidates, read_questions

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default="runs/20261119-162637_player-v2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--variant-pub", default="raw384")
    ap.add_argument("--variant-priv", default="raw384")
    ap.add_argument("--lam-pub", type=float, default=LAM)
    ap.add_argument("--lam-priv", type=float, default=LAM)
    ap.add_argument("--feat-pub", default="base", choices=tv.VARIANTS, help="特徵變體（預設＝原本的折衷版）")
    ap.add_argument("--feat-priv", default="base", choices=tv.VARIANTS)
    ap.add_argument("--side", choices=("own", "opp"), default="own", help="opp＝讀對手那一方的手")
    ap.add_argument("--layer", default="trunkfinal", help="候選點特徵取哪一層（例如 rconv10.out）")
    ap.add_argument("--cache-dir", default="", help="讀棋快取的資料夾（有就讀、沒有就讀完存起來）")
    ap.add_argument("--pools", default="pub,priv", help="只算某一池（之後用 --merge 合併）")
    ap.add_argument("--merge", nargs="+", default=[], help="把各池分開算的 tilt_test.npz 合成一份（不讀棋）")
    ap.add_argument("--sub", type=int, default=0, help="煙霧測試：每池只取前 N 題、前 N 位候選（不能拿去組版）")
    a = ap.parse_args(argv)
    require_hash_seed()
    if a.merge:
        return merge(a.merge, a.out)
    pools = tuple(x for x in POOLS if x in a.pools.split(","))
    if not pools or set(a.pools.split(",")) - set(POOLS):
        raise SystemExit(f"--pools {a.pools}")
    numerics()
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = ROOT / a.out if not Path(a.out).is_absolute() else Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    canon = Path(a.run) / "canon/player"
    cfg = {"pub": (a.variant_pub, a.lam_pub), "priv": (a.variant_priv, a.lam_priv)}
    feat = {"pub": a.feat_pub, "priv": a.feat_priv}
    if any(f != "base" and cfg[p][0] != "raw384" for p, f in feat.items()):
        raise SystemExit("特徵變體只接原始 384 維")
    info: dict = {"run": a.run, "K": tp.K, "stats": "per pool", "side": a.side,
                  "layer": a.layer, "cache": a.cache_dir or None,
                  "per pool": {p: {"variant": v, "lambda": lam, "feat": feat[p]} for p, (v, lam) in cfg.items()},
                  "pools": {}}
    info["pools computed"] = list(pools)
    data: dict = {}
    for p in pools:
        qs = read_questions(canon / player_test_file(p))
        cs = read_candidates(canon / candidates_file(p))
        cands = sorted({g.player_id for g in cs})
        if a.sub:
            qs, cands = qs[:a.sub], cands[:a.sub]
            cs = [g for g in cs if g.player_id in set(cands)]
        by = {c: sorted((g for g in cs if g.player_id == c), key=lambda g: g.game_id) for c in cands}
        n_g = {len(v) for v in by.values()}
        crow = [(g.sgf, g.color) for c in cands for g in by[c]]
        owner = np.repeat(np.arange(len(cands)), [len(by[c]) for c in cands])
        qrow = [(sg, col) for q in qs for sg, col in zip(q.sgfs, q.colors, strict=True)]
        qof = np.repeat(np.arange(len(qs)), [len(q.sgfs) for q in qs])
        rk = "ranks" in feat[p]
        cm = {"script": "A0276", "run": a.run, "pool": p, "sub": a.sub, "K": tp.K, "side": a.side, "layer": a.layer,
              "ranks": rk}
        cdir = Path(a.cache_dir) if a.cache_dir else None
        cg, cnone, csec = read_rows(crow, a.processes, rk, a.side, a.layer,
                                    cdir / f"{p}-cand.npz" if cdir else None, {**cm, "part": "candidates", "games": len(crow)})
        qg, qnone, qsec = read_rows(qrow, a.processes, rk, a.side, a.layer,
                                    cdir / f"{p}-q.npz" if cdir else None, {**cm, "part": "questions", "games": len(qrow)})
        data[p] = {"cands": cands, "qids": [q.question_id for q in qs], "cg": cg, "owner": owner,
                   "qg": qg, "qof": qof}
        info["pools"][p] = {"questions": len(qs), "candidates": len(cands), "games a candidate": sorted(n_g),
                            "candidate games": len(cg), "question games": len(qg),
                            "candidate games without own move": cnone, "question games without own move": qnone,
                            "read seconds": round(csec + qsec, 1)}
        say(f"{p}：題目 {len(qs)}（{len(qg)} 盤）、候選 {len(cands)}（{len(cg)} 盤）；讀 {csec + qsec:.0f} 秒")
    stats = {p: pool_stats(data[p]["cg"], cfg[p][0]) for p in pools}  # 每池只用自己的候選棋
    vstats = {p: tv.stats(data[p]["cg"]) for p in pools if feat[p] != "base"}
    arrays: dict = {}
    for p in pools:
        d = data[p]
        n = len(d["cands"])
        mu, sd, W = stats[p]
        lam = cfg[p][1]

        def pack(games, idx, p=p, mu=mu, sd=sd, W=W):
            return (tp.pack(games, idx, mu, sd, device, W) if feat[p] == "base"
                    else tv.pack_v(games, idx, feat[p], vstats[p], device))

        U = torch.zeros(n, tv.feat_dim(feat[p]) if feat[p] != "base" else (384 if W is None else W.shape[1]),
                        device=device)
        t0 = time.time()
        chunk = CAND_CHUNK if feat[p] == "base" else VAR_CAND_CHUNK
        for lo in range(0, n, chunk):
            cs_ = np.arange(lo, min(n, lo + chunk))
            ref = np.flatnonzero(np.isin(d["owner"], cs_))
            P = pack(d["cg"], ref)
            om = torch.from_numpy(d["owner"][ref] - lo).to(device)[P["game"]]
            U[lo:lo + len(cs_)] = tp.fit(P, om, len(cs_), lam)
            del P
        if feat[p] == "base":
            Q = pack(d["qg"], np.arange(len(d["qg"])))
            ll = tp.score(Q, len(d["qg"]), U)  # (題目盤數, 候選數)
            del Q
        else:
            ll = chunked_score(lambda idx, d=d, pack=pack: pack(d["qg"], idx), np.arange(len(d["qg"])), U, VAR_Q_CHUNK)
        s = np.zeros((len(d["qids"]), n))
        np.add.at(s, d["qof"], ll)
        if not np.isfinite(s).all():
            raise SystemExit(f"{p}: non-finite scores")
        arrays[f"{p}__scores"] = s
        arrays[f"{p}__cands"] = np.asarray(d["cands"])
        arrays[f"{p}__qids"] = np.asarray(d["qids"])
        info["pools"][p]["fit and score seconds"] = round(time.time() - t0, 1)
        say(f"{p}：擬合與計分 {time.time() - t0:.0f} 秒")
    np.savez(out / "tilt_test.npz", **arrays)
    h = hashlib.sha256((out / "tilt_test.npz").read_bytes()).hexdigest()
    (out / "SHA256SUMS").write_text(f"{h}  tilt_test.npz\n", encoding="utf-8")
    (out / "a0276.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    say(f"寫好 {out}/tilt_test.npz（{h[:12]}…）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
