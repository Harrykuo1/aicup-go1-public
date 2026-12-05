"""tilt 成員（每位候選一個走子偏好方向）在官方候選留一盤上的 600 × 600 分數矩陣。

切法同 ``official_check logo``（1 盤題十折、2／3／5 盤題各三組）；每組題每位候選用不是題目的那幾盤擬合 u_c
（``style_tilt_pilot.fit``），題目各盤在每位候選模型下的對數概似相加。特徵的平均、標準差（與主成分）只用該池自己的
候選棋，版本與 λ 每池各自指定；只讀候選檔（``candidates2``）。輸出 ``<out>/tilt.npz``（鍵 ``{pool}_{split}``、
``hash_{pool}_{split}``、``cands_{pool}``）與 ``SHA256SUMS``；``--merge``
把各池分開算的 ``tilt.npz`` 合成一份；``--cache-dir`` 存讀棋結果，換擬合方式時不用重讀。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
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
from A0259_official_check import POOLS, read_test_games, setup_pools, split_names

LAM = 0.3  # 調參集選出的 λ（原始 384 維）
FOLDS, KS, NSPLITS = list(range(10)), [1, 2, 3, 5], 3
CAND_CHUNK = 200  # 一次擬合幾位候選（各自獨立，分批只為了顯存）
VAR_CAND_CHUNK, VAR_Q_CHUNK = 50, 300  # 特徵變體（維度最多 4 倍）：一次擬合 50 位、題目一次算 300 盤（base 不變）


def chunked_score(pack, idx: np.ndarray, U, size: int) -> np.ndarray:
    """題目盤分批 pack 再算（每盤的對數概似各自獨立），(len(idx), 候選數)。"""
    out = []
    for lo in range(0, len(idx), size):
        Q = pack(idx[lo:lo + size])
        out.append(tp.score(Q, len(idx[lo:lo + size]), U))
        del Q
    return np.concatenate(out)


MOVE_WEIGHTS = ("all", "sur", "open", "hard")  # 每手的份量：加重能展現風格的手、減輕被迫手（all＝不加權）


def move_weights(games: list[dict], idx, kind: str) -> np.ndarray:
    """``idx`` 各盤每一手的份量（和 ``tp.pack`` 同一個串接順序），只用 Human SL 在那個局面的走子機率：all＝1；
    sur＝clip(1 − π(實下點), 0.05, 1)；open＝clip(1 − max π, 0.05, 1)；hard＝1[max π < 0.5]（只留非被迫局面；整盤
    都被迫時那盤每手 1e-3）。``sl`` 的第 0 格是 π 最大的點（TiltReader 的 topk 由大到小），實下點在第 ``sa`` 格。"""
    out = []
    for i in idx:
        sl, sa = games[i]["sl"], np.asarray(games[i]["sa"], np.int64)
        if kind == "all":
            w = np.ones(len(sa), np.float32)
        else:
            pmax = np.exp(sl[:, 0].astype(np.float64))
            pact = np.exp(sl[np.arange(len(sa)), sa].astype(np.float64))
            if kind == "sur":
                w = np.clip(1 - pact, 0.05, 1)
            elif kind == "open":
                w = np.clip(1 - pmax, 0.05, 1)
            elif kind == "hard":
                w = (pmax < 0.5).astype(np.float64)
                if len(w) and w.sum() == 0:
                    w = np.full(len(sa), 1e-3)
            else:
                raise SystemExit(f"move weight {kind}")
        out.append(np.asarray(w, np.float32))
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def wobjective(P: dict, owner_move: torch.Tensor, U: torch.Tensor, Wc: torch.Tensor, mw: torch.Tensor, lam: float
               ) -> tuple[torch.Tensor, torch.Tensor]:
    """``tp.objective`` 的加權版——每位候選「份量加權的平均對數概似」（Σ w·ll／Σ w），梯度同樣加權。"""
    C = U.shape[0]
    ll_c = torch.zeros(C, dtype=torch.float64, device=U.device)
    g = torch.zeros_like(U)
    n = P["X"].shape[0]
    ar = torch.arange(tp.CHUNK, device=U.device)
    for i in range(0, n, tp.CHUNK):
        X = P["X"][i:i + tp.CHUNK].float()
        m = X.shape[0]
        ow = owner_move[i:i + tp.CHUNK]
        wm = mw[i:i + tp.CHUNK]
        z = torch.einsum("msd,md->ms", X, U[ow]) + P["LP"][i:i + tp.CHUNK]
        z = z.masked_fill(~P["OK"][i:i + tp.CHUNK], float("-inf"))
        a = P["A"][i:i + tp.CHUNK]
        ll = z[ar[:m], a] - torch.logsumexp(z, dim=1)
        pr = torch.softmax(z, dim=1)
        gm = X[ar[:m], a] - torch.einsum("ms,msd->md", pr, X)
        ll_c.index_add_(0, ow, (ll * wm).double())
        g.index_add_(0, ow, gm * (wm / Wc[ow])[:, None])
    obj = -(ll_c / Wc.double()).sum() + lam / 2 * (U.double() ** 2).sum()
    return obj, -g + lam * U


def wfit(P: dict, owner_move: torch.Tensor, C: int, lam: float, mw: torch.Tensor) -> torch.Tensor:
    """``tp.fit`` 的加權版（同一個 L-BFGS 設定）。"""
    D = P["X"].shape[2]
    U = torch.zeros(C, D, device=P["X"].device, dtype=torch.float32, requires_grad=True)
    Wc = torch.zeros(C, device=U.device).index_add_(0, owner_move, mw).clamp_min(1e-6)
    opt = torch.optim.LBFGS([U], lr=1.0, max_iter=300, tolerance_grad=1e-6, tolerance_change=1e-9,
                            history_size=20, line_search_fn="strong_wolfe")

    def closure():
        with torch.no_grad():
            obj, grad = wobjective(P, owner_move, U, Wc, mw, lam)
        U.grad = grad
        return obj.float()

    opt.step(closure)
    return U.detach()


def wscore(Q: dict, ngames: int, U: torch.Tensor, mw: torch.Tensor) -> np.ndarray:
    """``tp.score`` 的加權版——每盤題目在每位候選模型下的「份量加權」對數概似總和。"""
    C = U.shape[0]
    out = torch.zeros(ngames, C, dtype=torch.float64, device=U.device)
    n = Q["X"].shape[0]
    ar = torch.arange(tp.CHUNK, device=U.device)
    for i in range(0, n, tp.CHUNK):
        X = Q["X"][i:i + tp.CHUNK].float()
        m = X.shape[0]
        z = torch.einsum("msd,cd->msc", X, U) + Q["LP"][i:i + tp.CHUNK][:, :, None]
        z = z.masked_fill(~Q["OK"][i:i + tp.CHUNK][:, :, None], float("-inf"))
        ll = z[ar[:m], Q["A"][i:i + tp.CHUNK]] - torch.logsumexp(z, dim=1)
        out.index_add_(0, Q["game"][i:i + tp.CHUNK], (ll * mw[i:i + tp.CHUNK][:, None]).double())
    return out.cpu().numpy()


def numerics() -> None:
    """擬合的全域數值設定和讀棋時建 HumanNet 的設定一樣（確定性核心＋TF32）。讀快取時不會建網路，
    沒有這一步，擬合會改用完整 fp32、非確定性的 index_add，結果和直接讀差在小數點後三位。"""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def say(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


FLIP = {"B": "W", "W": "B"}


def read_rows_tilt(rows: list[tuple[str, str]], processes: int, ranks: bool = False, side: str = "own",
                   layer: str = "trunkfinal") -> tuple[list[dict | None], float]:
    """(sgf, 執色) 照順序讀；沒有那一方的手的盤給 None。
    ``ranks``：多跑八個段位設定（``tilt_variants.RankTiltReader``）。手數都存（phase 變體用）。
    ``side``："opp" 讀對手那一方的手（執色反過來）。``layer``：候選點特徵取哪一層。"""
    if side == "opp":
        rows = [(sg, FLIP[c]) for sg, c in rows]
    elif side != "own":
        raise SystemExit(f"side {side}")
    games: list[dict | None] = [None] * len(rows)
    t0 = time.time()
    if ranks:
        if layer != "trunkfinal":
            raise SystemExit("八個段位設定只接最後一層")
        for gi, ply, sx, sl, so, sa, sr in tv.RankTiltReader(k=tp.K, processes=processes).iter_games(rows):
            games[gi] = {"ply": ply, "sx": sx, "sl": sl, "so": so, "sa": sa, "sr": sr}
    else:
        for gi, x, ply, sx, sl, so, sa in tp.TiltReader(k=tp.K, processes=processes, layer=layer).iter_games(rows):
            games[gi] = {"ply": np.asarray(ply), "sx": sx, "sl": sl, "so": so, "sa": sa}
    return games, time.time() - t0


def read_pool(cands, by, processes: int, ranks: bool = False, side: str = "own",
              layer: str = "trunkfinal") -> tuple[list[dict | None], float]:
    """候選順序 × 每人 10 盤（遊戲編號順序），同 ``official_check.pool_order``。沒有自己的手的盤給 None。"""
    rows = [(g.sgf, g.color) for c in cands for g in by[c]]
    return read_rows_tilt(rows, processes, ranks, side, layer)


def save_cache(path: Path, games: list[dict], meta: dict) -> None:
    """讀完的每盤特徵存成一個檔（各鍵串起來＋每盤手數），之後換擬合方式不用重讀。"""
    keys = sorted(games[0])
    lens = np.array([len(g["sa"]) for g in games], np.int64)
    arrays = {k: np.concatenate([g[k] for g in games]) for k in keys}
    np.savez(path, lens=lens, **arrays)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load_cache(path: Path, meta: dict) -> list[dict]:
    got = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if got != meta:
        raise SystemExit(f"快取 {path} 的設定不同：{got} ≠ {meta}")
    z = np.load(path)
    lens = z["lens"]
    off = np.concatenate([[0], np.cumsum(lens)])
    data = {k: z[k] for k in z.files if k != "lens"}
    return [{k: v[off[i]:off[i + 1]] for k, v in data.items()} for i in range(len(lens))]


def empty_game() -> dict:
    s = tp.K + 1
    return {"sx": np.zeros((0, s, 384), np.float16), "sl": np.zeros((0, s), np.float32),
            "so": np.zeros((0, s), bool), "sa": np.zeros(0, np.int64), "ply": np.zeros(0, np.int64)}


def empty_game_ranks() -> dict:
    return {**empty_game(), "sr": np.zeros((0, tp.K + 1, 8), np.float32)}


def pool_stats(games: list[dict], variant: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """一池候選棋全部候選點的平均、標準差（與 pca64 的主成分方向），不看身分。"""
    n, s1, s2 = 0, np.zeros(384), np.zeros((384, 384))
    for x in games:
        v = x["sx"][x["so"]].astype(np.float64)
        n, s1, s2 = n + len(v), s1 + v.sum(axis=0), s2 + v.T @ v
    mu = s1 / n
    cov = s2 / n - np.outer(mu, mu)
    sd = np.sqrt(np.clip(np.diag(cov), 0, None)) + 1e-6
    W = None
    if variant == "pca64":
        _, vec = np.linalg.eigh(cov / np.outer(sd, sd))
        W = vec[:, ::-1][:, :64].astype(np.float32)
    elif variant != "raw384":
        raise SystemExit(f"variant {variant}")
    return mu.astype(np.float32), sd.astype(np.float32), W


def split_matrix(games: list[dict], n: int, q: np.ndarray, mu, sd, device, lam: float = LAM,
                 W: np.ndarray | None = None, feat: str = "base", vst: dict | None = None,
                 wf: str = "all", ws: str = "all") -> np.ndarray:
    """一組題：(題目＝候選 i 在 q[i] 的那幾盤) × (候選 j 用其餘盤擬合的模型) 的對數概似總和。
    ``feat`` 不是 base 時，候選點特徵照 ``tilt_variants.pack_v``（``vst``＝該池的 `tv.stats`）。"""
    def pack(idx):
        return tp.pack(games, idx, mu, sd, device, W) if feat == "base" else tv.pack_v(games, idx, feat, vst, device)

    gidx = np.arange(n * 10).reshape(n, 10)
    qmask = np.zeros((n, 10), bool)
    qmask[np.arange(n)[:, None], q] = True
    U = torch.zeros(n, tv.feat_dim(feat) if feat != "base" else (384 if W is None else W.shape[1]), device=device)
    chunk = CAND_CHUNK if feat == "base" else VAR_CAND_CHUNK
    for lo in range(0, n, chunk):
        cs = np.arange(lo, min(n, lo + chunk))
        ref = np.concatenate([gidx[c][~qmask[c]] for c in cs])
        owner = np.concatenate([np.full((~qmask[c]).sum(), k) for k, c in enumerate(cs)])
        P = pack(ref)
        om = torch.from_numpy(owner).to(device)[P["game"]]
        if wf == "all":  # 不加權的擬合
            U[lo:lo + len(cs)] = tp.fit(P, om, len(cs), lam)
        else:  # 每手加權的擬合
            U[lo:lo + len(cs)] = wfit(P, om, len(cs), lam, torch.from_numpy(move_weights(games, ref, wf)).to(device))
        del P
    qg = gidx[qmask].reshape(n, -1)  # 每列：候選 i 的題目各盤（照 q 的位置排序後）
    if feat == "base" and ws != "all":  # 計分時每手加權
        Q = pack(qg.reshape(-1))
        ll = wscore(Q, qg.size, U, torch.from_numpy(move_weights(games, qg.reshape(-1), ws)).to(device))
        del Q
    elif feat == "base":
        Q = pack(qg.reshape(-1))
        ll = tp.score(Q, qg.size, U)  # (題目盤數, n)
        del Q
    else:
        ll = chunked_score(pack, qg.reshape(-1), U, VAR_Q_CHUNK)
    return ll.reshape(n, qg.shape[1], n).sum(axis=1)


def pool_of(key: str) -> str | None:
    for p in POOLS:
        if re.search(rf"(^|_){p}(_|$)", key):
            return p
    return None


def merge(files: list[str], out_dir: str) -> int:
    """各池分開算的 tilt.npz 合成一份（池不能重複；鍵與內容原樣）。"""
    out = ROOT / out_dir if not Path(out_dir).is_absolute() else Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    arrays: dict = {}
    src: dict = {}
    for f in files:
        z = np.load(f)
        for k in z.files:
            if k in arrays or pool_of(k) is None:
                raise SystemExit(f"{k}：重複或認不出是哪一池")
            arrays[k] = z[k]
        info_f = Path(f).parent / "a0271.json"
        src[f] = {"sha256": hashlib.sha256(Path(f).read_bytes()).hexdigest(),
                  "a0271": json.loads(info_f.read_text(encoding="utf-8")) if info_f.exists() else None}
    if sorted({pool_of(k) for k in arrays}) != sorted(POOLS):
        raise SystemExit(f"合併後的池不對：{sorted({pool_of(k) for k in arrays})}")
    np.savez(out / "tilt.npz", **arrays)
    h = hashlib.sha256((out / "tilt.npz").read_bytes()).hexdigest()
    (out / "SHA256SUMS").write_text(f"{h}  tilt.npz\n", encoding="utf-8")
    (out / "a0271.json").write_text(json.dumps({"merged from": src}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    say(f"合併好 {out}/tilt.npz（{h[:12]}…）")
    return 0


def main(argv=None) -> int:
    from aicup_go.common.repro import require_hash_seed

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--test-dir", default="data/raw/test/20261108/player")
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
    ap.add_argument("--pools", default="pub,priv", help="只讀、只算某一池（結果和一次算兩池相同）")
    ap.add_argument("--merge", nargs="+", default=[], help="把各池分開算的 tilt.npz 合成一份（不讀棋）")
    ap.add_argument("--sub", type=int, default=0, help="煙霧測試：每池只用前 N 位候選（雜湊就和整包對不上）")
    ap.add_argument("--move-weight-fit", default="all", choices=MOVE_WEIGHTS,
                    help="擬合時每手的份量（all＝原本的折衷版，逐位不變）")
    ap.add_argument("--move-weight-score", default="all", choices=MOVE_WEIGHTS,
                    help="計分時每手的份量（all＝原本）")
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
    full = read_test_games(Path(a.test_dir))
    splits = split_names(FOLDS, KS, NSPLITS)
    if a.sub:
        keep = {p: set(sorted({g.player_id for g in full[p]})[:a.sub]) for p in POOLS}
        full = {p: [g for g in full[p] if g.player_id in keep[p]] for p in POOLS}
    st = setup_pools({p: full[p] for p in POOLS}, splits)
    cfg = {"pub": (a.variant_pub, a.lam_pub), "priv": (a.variant_priv, a.lam_priv)}
    feat = {"pub": a.feat_pub, "priv": a.feat_priv}
    if any(f != "base" and cfg[p][0] != "raw384" for p, f in feat.items()):
        raise SystemExit("特徵變體只接原始 384 維")
    if (a.move_weight_fit, a.move_weight_score) != ("all", "all") and any(f != "base" for f in feat.values()):
        raise SystemExit("--move-weight-* 只接原本的折衷版（--feat base）")
    info: dict = {"side": a.side, "layer": a.layer, "cache": a.cache_dir or None,
                  "per pool": {p: {"variant": v, "lambda": lam, "feat": feat[p]} for p, (v, lam) in cfg.items()},
                  "stats": "per pool",
                  "K": tp.K, "splits": splits, "pools computed": list(pools), "pools": {}}
    if (a.move_weight_fit, a.move_weight_score) != ("all", "all"):  # 只在有給每手份量時多記
        info["move weights"] = {"fit": a.move_weight_fit, "score": a.move_weight_score}
    games: dict = {}
    for p in pools:
        cands, by = st["order"][p]
        cmeta = {"script": "A0271", "test dir": a.test_dir, "pool": p, "sub": a.sub, "K": tp.K, "side": a.side,
                 "layer": a.layer, "ranks": "ranks" in feat[p], "games": len(cands) * 10}
        cpath = Path(a.cache_dir) / f"{p}.npz" if a.cache_dir else None
        if cpath is not None and cpath.exists():
            t0 = time.time()
            games[p] = load_cache(cpath, cmeta)
            none, sec = [i for i, x in enumerate(games[p]) if len(x["sa"]) == 0], time.time() - t0
            say(f"{p}：讀快取 {cpath}（{sec:.0f} 秒）")
        else:
            g, sec = read_pool(cands, by, a.processes, ranks="ranks" in feat[p], side=a.side, layer=a.layer)
            none = [i for i, x in enumerate(g) if x is None]
            games[p] = [x if x is not None else (empty_game_ranks() if "ranks" in feat[p] else empty_game()) for x in g]
            if cpath is not None:
                cpath.parent.mkdir(parents=True, exist_ok=True)
                save_cache(cpath, games[p], cmeta)
        ng = len(games[p])
        info["pools"][p] = {"candidates": len(cands), "games": ng, "games without own move": len(none),
                            "read seconds": round(sec, 1), "games per second": round(ng / max(sec, 1e-9), 2)}
        say(f"{p}：讀 {ng} 盤 {sec:.0f} 秒；沒有該方的手 {len(none)} 盤")
    stats = {p: pool_stats(games[p], cfg[p][0]) for p in games}
    vstats = {p: tv.stats(games[p]) for p in games if feat[p] != "base"}  # 每池只用自己的候選棋
    arrays: dict = {}
    for p in pools:
        cands, by = st["order"][p]
        for s in splits:
            t0 = time.time()
            mu, sd, W = stats[p]
            m = split_matrix(games[p], len(cands), np.asarray(st["q"][(p, s)]), mu, sd, device, cfg[p][1], W,
                             feat[p], vstats.get(p), a.move_weight_fit, a.move_weight_score)
            arrays[f"{p}_{s}"] = m.astype(np.float32)
            arrays[f"hash_{p}_{s}"] = np.asarray(st["hash"][(p, s)])
            say(f"{p} {s}：{time.time() - t0:.0f} 秒")
    from A0259_official_check import official_id

    for p in pools:  # 候選用官方編號存
        arrays[f"cands_{p}"] = np.asarray([official_id(c) for c in st["order"][p][0]])
        arrays[f"pool_hash_{p}"] = np.asarray(st["pool hash"][p])
    np.savez(out / "tilt.npz", **arrays)
    h = hashlib.sha256((out / "tilt.npz").read_bytes()).hexdigest()
    (out / "SHA256SUMS").write_text(f"{h}  tilt.npz\n", encoding="utf-8")
    (out / "a0271.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    say(f"寫好 {out}/tilt.npz（{h[:12]}…）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
