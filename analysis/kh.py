"""17 個比對頭（pkg13 的 final K-head）在「遮掉或降權某些手」下重算盤向量，再算留一盤上的比對頭家族矩陣；不重練。

``vec``：讀 ``kx.py`` 存的逐手特徵與標記，每個臂、每個頭算每盤的盤向量（每手權重 w：0＝遮掉、1＝照常，中間＝注意力 logit
加 log w、平均池化用 w 加權；``all`` 臂要等於上傳批次的 ``features.npz``）；``mats``：17 個頭各自 ``kg_head.pool_lr``（C 10）、
逐列 z 後照 pkg13 份量相加＝比對頭家族 → ``fam_<臂>_<pool>.npz``。

    PYTHONHASHSEED=0 uv run --locked python analysis/kh.py vec --pool pub --kx <tmp>/kx --out <tmp>/kh
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

MAIN = Path(__file__).resolve().parents[1]  # repo 根目錄
sys.path.insert(0, str(MAIN / "src"))
sys.path.insert(0, str(MAIN / "analysis"))
RUN = MAIN / "runs/server4/20261119-162637_player-v2"
CANON = RUN / "canon/player"
FEAT = RUN / "kg/features.npz"
PKG = MAIN / "runs/server4/20261120-094830_a0259/logo"


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def heads():
    return json.loads((MAIN / "configs/khead_rounds/heads17.json").read_text())


def arm_weights(stats: np.ndarray, flags: np.ndarray, game: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """每手的權重（每個臂）。stats＝(π實下點, π最大, 熵, 實下點名次)；flags＝(atari, capture, contact)。"""
    pa, pmax, ent, rank = stats.T
    forced = flags[:, 0] | flags[:, 1]
    if game is None:
        game = np.zeros(len(pa), np.int64)
    prev_forced = np.zeros(len(pa), bool)  # 同一盤自己的上一手是被逼的手
    prev_forced[1:] = forced[:-1] & (game[1:] == game[:-1])
    regain = prev_forced & ~forced  # 一段被逼的應手後，第一手自由的手（拿回主動權）
    obvious = (rank == 0) & (pmax >= 0.8)
    one = np.ones(len(pa), np.float32)
    return {
        "all": one,
        "nof": np.where(forced, 0.0, 1.0).astype(np.float32),
        "soft": np.where(forced, 0.3, 1.0).astype(np.float32),
        "noobv": np.where(obvious, 0.0, 1.0).astype(np.float32),
        "nofo": np.where(forced | obvious, 0.0, 1.0).astype(np.float32),
        "sur": np.clip(1.0 - pa, 0.05, 1.0).astype(np.float32),
        "fonly": np.where(forced, 1.0, 0.0).astype(np.float32),  # 對照：只看被逼的手
        "rk3": np.where(rank >= 3, 1.0, 0.0).astype(np.float32),  # 只看「Human SL 前 3 名以外」的手（出人意料的手）
        "regain": np.where(regain, 2.5, np.where(forced, 0.3, 1.0)).astype(np.float32),  # 拿回主動權那手 ×2.5、被逼的手 0.3
    }


def head_forward(torch, net, x, ply, W):
    """MoveHead.forward 的同一套算法，每手權重 W (B, M)；W＝0 的手不進注意力、不進平均（＝原本的 mask）。"""
    import torch.nn.functional as F

    from aicup_go.player.kg_head import BUCKETS

    B = W.shape[0]
    mask = W > 0
    b = torch.clamp(ply // 10, 0, BUCKETS - 1)
    z = net.mlp(torch.cat([(x.float() - net.mu) / net.sd, net.ply(b)], dim=-1))  # (M, H)
    z = z[None].expand(B, -1, -1).contiguous()
    if net.blocks is not None:
        if net.pos is not None:
            z = z + net.pos(torch.clamp(ply, 0, net.pos.num_embeddings - 1))[None]
        keep = mask.clone()
        keep[:, 0] |= ~mask.any(dim=1)
        for blk in net.blocks:
            z = blk(z, keep)
    m = W[..., None]
    a = net.att(z) + torch.log(W.clamp(min=1e-12))[..., None]
    a = a.masked_fill(~mask[..., None], -1e4)
    w = torch.softmax(a, dim=1) * mask[..., None].float()
    pooled = (w[..., None] * z[:, :, None, :]).sum(1).flatten(1)
    mean = (z * m).sum(1) / m.sum(1).clamp(min=1e-12)
    return F.normalize(net.out(torch.cat([pooled, mean], dim=-1)), dim=-1), w


def cmd_vec(a) -> int:
    import torch

    from aicup_go.common.repro import seed_everything
    from aicup_go.player.kg_head import build_head

    seed_everything(0, deterministic=True)
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(0.25)
    dev = torch.device("cuda")
    p = a.pool
    kx = Path(a.kx)
    meta = np.load(kx / f"meta_{p}.npz")
    X = np.load(kx / f"x_{p}.npy", mmap_mode="r")
    ply_all, g_all, st_all, fl_all = meta["ply"], meta["game"], meta["stats"], meta["flags"]
    n_games = len(meta["ids"])
    starts = np.searchsorted(g_all, np.arange(n_games + 1))
    W_all = arm_weights(st_all, fl_all, g_all)
    arms = list(W_all)
    H = heads()
    nets = {}
    for name, h in H.items():
        ck = torch.load(MAIN / h["path"], map_location="cpu", weights_only=False)
        cfg, sd = ck["config"], ck["state_dict"]
        net = build_head(cfg, sd["mu"], sd["sd"])
        net.load_state_dict(sd)
        nets[name] = (cfg, net.eval().to(dev))
    out = {f"{arm}|{name}": np.zeros((n_games, nets[name][0]["dim"]), np.float32) for arm in arms for name in nets}
    pa_, pmax_, ent_, rank_ = st_all.T
    cats = {"forced": fl_all[:, 0] | fl_all[:, 1], "atari": fl_all[:, 0], "capture": fl_all[:, 1],
            "contact": fl_all[:, 2], "obvious": (rank_ == 0) & (pmax_ >= 0.8), "top1": rank_ == 0,
            "rank>=3": rank_ >= 3, "early<30": ply_all < 30, "late>=150": ply_all >= 150}
    diag = {name: {c: [0.0, 0.0] for c in cats} for name in nets}
    t = time.time()
    with torch.no_grad():
        for gi in range(n_games):
            lo, hi = starts[gi], starts[gi + 1]
            if hi <= lo:
                raise SystemExit(f"game {gi} has no own move")
            for name, (cfg, net) in nets.items():
                cap = cfg["cap"]
                hh = min(hi, lo + cap)
                xx = torch.from_numpy(np.asarray(X[lo:hh])).to(dev)
                pl = torch.from_numpy(ply_all[lo:hh].astype(np.int64)).to(dev)
                Wn = np.stack([W_all[arm][lo:hh] for arm in arms])
                empty = Wn.sum(axis=1) <= 0
                Wn[empty] = 1.0  # 全被遮掉的盤：照常
                v, att = head_forward(torch, net, xx, pl, torch.from_numpy(Wn).to(dev))
                v = v.double().cpu().numpy()
                att0 = att[arms.index("all")].mean(dim=1).double().cpu().numpy()  # (M,) 4 個注意力頭平均
                for cat, msk in cats.items():
                    sel = msk[lo:hh]
                    diag[name][cat][0] += float(att0[sel].sum())
                    diag[name][cat][1] += float(sel.mean())
                for i, arm in enumerate(arms):
                    out[f"{arm}|{name}"][gi] = v[i]
            if gi % 1000 == 0:
                say(f"{p}: {gi}/{n_games} 盤 {time.time() - t:.0f} 秒")
    # 核對：all 臂＝上傳批次的 features.npz
    chk = check_all(p, meta["ids"], out)
    say("核對", json.dumps(chk))
    dd = {name: {c: {"attention share": v[0] / n_games, "move share": v[1] / n_games,
                      "ratio": (v[0] / max(v[1], 1e-12))} for c, v in d.items()} for name, d in diag.items()}
    (Path(a.out) / f"attn_{p}.json").write_text(json.dumps(dd, indent=1))
    np.savez(Path(a.out) / f"vec_{p}.npz", **{k.replace("|", "__"): v for k, v in out.items()},
             arms=np.array(arms), heads=np.array(list(nets)), ids=meta["ids"])
    (Path(a.out) / f"vec_{p}_check.json").write_text(json.dumps(chk, indent=1))
    return 0


def canon_rows(p: str, ids: np.ndarray):
    """canon 檔的候選盤 → kx 的盤序（官方 game id 對齊）＋ features.npz 的列。"""
    from A0259_official_check import official_id

    from aicup_go.bench.layout import candidates_file
    from aicup_go.player.kg_lr import job_key
    from aicup_go.submit.formats import read_candidates

    games = read_candidates(CANON / candidates_file(p))
    pos = {str(official_id(str(g))): i for i, g in enumerate(ids)}
    games = [g for g in games if official_id(g.game_id) in pos]
    return games, {(g.sgf, g.color): pos[official_id(g.game_id)] for g in games}, \
        {(g.sgf, g.color): job_key(g.sgf, g.color) for g in games}


def check_all(p, ids, out) -> dict:
    games, row, key = canon_rows(p, ids)
    z = np.load(FEAT, allow_pickle=False)
    kidx = {str(k): i for i, k in enumerate(z["keys"])}
    fh = [str(h) for h in z["head_names"]]
    res = {}
    for name, h in heads().items():
        ref = np.asarray(z[f"head_{fh.index(h['feat_head'])}"])
        mine = np.stack([out[f"all|{name}"][row[j]] for j in row])
        theirs = np.stack([ref[kidx[key[j]]] for j in row])
        cos = (mine * theirs).sum(1) / (np.linalg.norm(mine, axis=1) * np.linalg.norm(theirs, axis=1))
        res[name] = {"min cos": float(cos.min()), "mean cos": float(cos.mean())}
    return res


# ---------------- mats -----------------------------------------------------------------------------

G: dict = {}


def _fam(job):
    """一個臂、一組切法：17 個頭的 pool_lr → 逐列 z → 照整包份量加總。"""
    import A0259_official_check as a59

    from aicup_go.player.fusion import zscore_rows
    from aicup_go.player.kg_head import pool_lr

    arm, p, s = job
    t = time.time()
    inp, cands = a59.episode(p, s)
    qset = {(sg, c) for q in inp.questions[p] for sg, c in zip(q.sgfs, q.colors)}
    base_arm, qonly = (arm[:-2], True) if arm.endswith("_q") else (arm, False)
    fam = None
    for name, w in G["w"].items():
        V = G["vec"][f"{base_arm}__{name}"]
        if qonly:
            A = G["vec"][f"all__{name}"]
            vec = {j: (V[r] if j in qset else A[r]) for j, r in G["row"].items()}
        else:
            vec = {j: V[r] for j, r in G["row"].items()}
        s_ = a59.checked(name, p, s, pool_lr(vec, inp, 10.0, 1), cands)
        zz = w * zscore_rows(s_)
        fam = zz if fam is None else fam + zz
    return arm, s, fam.astype(np.float32), round(time.time() - t, 1)


def cmd_mats(a) -> int:
    import A0259_official_check as a59

    p = a.pool
    meta = np.load(PKG / "meta.npz", allow_pickle=False)
    splits = sorted(k.split("_", 2)[2] for k in meta.files if re.fullmatch(rf"hash_{p}_(k\d+[fs]\d+)", k))
    if a.splits:
        splits = [s for s in splits if s in a.splits.split(",")]
    from aicup_go.bench.layout import candidates_file
    from aicup_go.submit.formats import read_candidates

    games = read_candidates(CANON / candidates_file(p))
    st = a59.setup_pools({p: games}, splits)
    for s in splits:
        if st["hash"][(p, s)] != str(meta[f"hash_{p}_{s}"]):
            raise SystemExit(f"{p} {s}: 切法雜湊和整包不同")
    a59.G.update(st)
    vz = np.load(Path(a.kh) / f"vec_{p}.npz")
    _, row, _ = canon_rows(p, vz["ids"])
    G["row"] = row
    G["vec"] = {k: vz[k].astype(np.float64) for k in vz.files if "__" in k}
    info = json.loads((PKG / "spec.json").read_text())
    G["w"] = {n: float(info["weights"][n]) for n in heads()}
    arms = a.arms.split(",")
    jobs = [(arm, p, s) for arm in arms for s in splits]
    res: dict = {}
    t = time.time()
    with get_context("fork").Pool(a.workers) as mp:
        for arm, s, fam, sec in mp.imap_unordered(_fam, jobs):
            res[f"{arm}|{p}_{s}"] = fam
            say(f"{arm} {p} {s} {sec} 秒（累計 {time.time() - t:.0f}）")
    for arm in arms:
        np.savez(Path(a.kh) / f"fam_{arm}_{p}.npz", **{k.split("|")[1]: v for k, v in res.items()
                                                       if k.split("|")[0] == arm})
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("vec")
    v.add_argument("--pool", required=True)
    v.add_argument("--kx", required=True)
    v.add_argument("--out", required=True)
    m = sub.add_parser("mats")
    m.add_argument("--pool", required=True)
    m.add_argument("--kh", required=True)
    m.add_argument("--arms", required=True)
    m.add_argument("--splits", default="")
    m.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    Path(getattr(a, "out", None) or a.kh).mkdir(parents=True, exist_ok=True) if a.cmd == "vec" else None
    return {"vec": cmd_vec, "mats": cmd_mats}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
