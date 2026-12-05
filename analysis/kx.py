"""官方候選每盤「自己的手」的逐手 Human SL 特徵（同 K-head 讀棋：rank_1k、maxply 250），每手另存 π 統計與棋盤標記。

π 統計：實下點的 π、π 最大值、π 的熵、實下點的名次（比它大的點數）；標記：atari（對手上一手叫吃自己某塊棋之後的回應）、
capture（這手提子）、contact（貼著對手上一手）。盤的順序＝``official_check logo`` 的 ``meta.npz`` ``games_<pool>``（600 人
× 10 盤）。輸出到 ``--out``：``x_<pool>.npy``（逐手 768 維 float16）、``meta_<pool>.npz``、``info_<pool>.json``，接著給 ``kh.py vec``。

    PYTHONHASHSEED=0 uv run --locked python analysis/kx.py --pool pub --out <dir> [--limit 200]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

MAIN = Path(__file__).resolve().parents[1]  # repo 根目錄
sys.path.insert(0, str(MAIN / "src"))
sys.path.insert(0, str(MAIN / "analysis"))
PKG = MAIN / "runs/server4/20261120-094830_a0259/logo"
TEST_DIR = MAIN / "data/raw/test/20261108/player"


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def flags_of(job):
    """每個自己的手（照 ply）→ (atari, capture, contact)。"""
    sgf, color, maxply = job
    from aicup_go.common.board import BLACK, WHITE, Board, IllegalMoveError
    from aicup_go.common.moves import PASS, game_points

    own = BLACK if color == "B" else WHITE
    colors, points = game_points(sgf)
    board = Board(19)
    nb = board._nbrs
    out = {}
    last_opp = PASS
    for ply, (c, p) in enumerate(zip(colors.tolist(), points.tolist())):
        if ply >= maxply:
            break
        stone = WHITE if c else BLACK
        if p == PASS:
            try:
                board.play(stone, None)
            except Exception:  # noqa: BLE001
                pass
            if stone != own:
                last_opp = PASS
            continue
        if stone == own:
            atari = contact = False
            if last_opp != PASS and last_opp < 361:
                contact = p in nb[last_opp]
                for q in nb[last_opp]:
                    if board.stones[q] == own:
                        _, libs = board.group(q)
                        if len(libs) == 1:
                            atari = True
                            break
            try:
                res = board.play(stone, p)
                cap = len(res.captured) > 0
            except IllegalMoveError:
                cap = False
            out[ply] = (atari, cap, contact)
        else:
            try:
                board.play(stone, p)
            except IllegalMoveError:
                pass
            last_opp = p
    return out


def main(argv=None) -> int:
    import torch

    from aicup_go.player.kg_head import MoveReader
    from aicup_go.submit.formats import read_candidates
    from aicup_go.submit.v2 import set_files

    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--proc", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--gpu-frac", type=float, default=0.25)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = a.pool
    with np.load(PKG / "meta.npz", allow_pickle=False) as z:
        ids = z[f"games_{p}"].ravel()
    raw = {g.game_id: (g.sgf, g.color) for g in read_candidates(set_files(TEST_DIR, p + "2")[1])}
    jobs = [raw[str(g)] for g in ids]
    if a.limit:
        jobs = jobs[:a.limit]
    maxply = 250
    t0 = time.time()
    with get_context("fork").Pool(a.proc) as mp:  # 先做 CPU 的標記（還沒碰 CUDA）
        fl = mp.map(flags_of, [(s, c, maxply) for s, c in jobs], chunksize=20)
    say(f"{p}: 標記 {len(fl)} 盤 {time.time() - t0:.0f} 秒")

    torch.cuda.set_per_process_memory_fraction(a.gpu_frac)
    reader = MoveReader(profile="rank_1k", maxply=maxply, processes=a.proc, batch=256, flush=4096)
    stats_rows: list[np.ndarray] = []

    def _read(chunk):
        from katago.train.model_pytorch import ExtraOutputs

        net = reader.net()
        bias = net.profile_bias((reader.profile,))[0]
        bins = np.concatenate([r[0] for _, r in chunk])
        glob = np.concatenate([r[1] for _, r in chunk])
        tgt = np.concatenate([r[2] for _, r in chunk])
        rows, st = [], []
        with torch.no_grad():
            for i in range(0, len(bins), reader.batch):
                xb, xg = net.inputs(bins[i:i + reader.batch], glob[i:i + reader.batch])
                eo = ExtraOutputs(["trunkfinal"])
                pol = net.model(xb, xg, input_meta=bias.expand(len(xb), -1),
                                extra_outputs=eo)[0][0][:, 0, :]
                tf = eo.returned["trunkfinal"].flatten(2)
                t = torch.from_numpy(tgt[i:i + reader.batch]).to(net.device)
                ar = torch.arange(len(t), device=net.device)
                h = tf[ar, :, t]
                occupied = (xb[:, 1] + xb[:, 2]).reshape(len(xb), -1) > 0
                pi = torch.softmax(pol[:, :361].masked_fill(occupied, float("-inf")), dim=1)
                expect = (tf * pi[:, None, :]).sum(dim=2)
                rows.append(torch.cat([h, h - expect], dim=1).half().cpu().numpy())
                pa = pi[ar, t]
                pmax = pi.max(dim=1).values
                ent = -(pi * torch.log(pi.clamp(min=1e-12))).sum(dim=1)
                rank = (pi > pa[:, None]).sum(dim=1).float()
                st.append(torch.stack([pa, pmax, ent, rank], dim=1).float().cpu().numpy())
        x = np.concatenate(rows)
        s = np.concatenate(st)
        res, k = [], 0
        for gi, (_, _, tg, ply) in chunk:
            res.append((gi, x[k:k + len(tg)], ply, s[k:k + len(tg)]))
            k += len(tg)
        return res

    reader._read = _read  # 同一套讀法，多回傳 π 統計
    cap_rows = len(jobs) * ((maxply + 1) // 2)  # 自己的手最多 125 手／盤
    xm = np.lib.format.open_memmap(out / f"x_{p}.npy", mode="w+", dtype=np.float16, shape=(cap_rows, 768))
    plys, sts, gidx = [], [], []
    t1 = time.time()
    done = n = 0
    for gi, x, ply, st in reader.iter_games(jobs):
        xm[n:n + len(ply)] = x
        n += len(ply)
        plys.append(ply.astype(np.int16))
        sts.append(st)
        gidx.append(np.full(len(ply), gi, dtype=np.int32))
        done += 1
        if done % 500 == 0:
            xm.flush()
            say(f"{done}/{len(jobs)} 盤，{n} 手，{n / (time.time() - t1):.0f} 手/秒")
    xm.flush()
    del xm
    ply = np.concatenate(plys)
    st = np.concatenate(sts)
    g = np.concatenate(gidx)
    f = np.array([fl[gi].get(int(pl), (False, False, False)) for gi, pl in zip(g.tolist(), ply.tolist())],
                 dtype=bool).reshape(-1, 3)
    np.savez(out / f"meta_{p}.npz", ply=ply, game=g, stats=st, flags=f, ids=ids[:len(jobs)], rows=n)
    info = {"pool": p, "games": len(jobs), "games with moves": int(len(np.unique(g))), "moves": int(len(ply)),
            "seconds": round(time.time() - t0), "atari": float(f[:, 0].mean()), "capture": float(f[:, 1].mean()),
            "contact": float(f[:, 2].mean()), "pmax>=0.8": float((st[:, 1] >= 0.8).mean()),
            "actual is top": float((st[:, 3] == 0).mean())}
    (out / f"info_{p}.json").write_text(json.dumps(info, indent=1))
    say(info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
