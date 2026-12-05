"""tilt 成員的特徵變體（``--feat`` 選項用的讀棋與打包函式）。

讀棋同 ``style_tilt_pilot``，另外對同一批局面多跑 8 次網路，取八個段位設定（``humannet.PROFILES``：15k～7d）在
同一組候選點上的 log 機率。變體（原始 384 維、K 16）：base；temp（多 1 維 rank_1k 的
log 機率，即每位候選自己的溫度）；ranks（多 8 維，八個段位設定各自的 log 機率）；phase（共用方向＋開局、中盤、收官
各自的修正）；ranks+phase。額外的維度用 ``stats`` 算的平均與標準差標準化（全部有效候選點）。``RankTiltReader``、
``stats``、``pack_v`` 供 tilt 成員的 ``--feat`` 選項使用。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import A0269_style_tilt_pilot as tp

VARIANTS = ("base", "temp", "ranks", "phase", "ranks+phase")
PHASES = (60, 160)  # ply < 60、60～159、≥ 160（kg-dev 的開局／中盤分界）


def feat_dim(variant: str) -> int:
    base = {"base": 384, "temp": 385, "ranks": 392, "phase": 384, "ranks+phase": 392}[variant]
    return 4 * base if "phase" in variant else base


class RankTiltReader(tp.TiltReader):
    """TiltReader 再加八個段位設定在同一組候選點上的 log 機率。``iter_games`` 每盤給
    (index, plies, 候選點特徵 (moves, K+1, 384) float16, rank_1k log π (moves, K+1), 有效與否, 實下點在第幾格,
    八個段位設定的 log π (moves, K+1, 8))。"""

    def _read(self, chunk):
        from katago.train.model_pytorch import ExtraOutputs

        from aicup_go.katago.humannet import PROFILES

        net = self.net()
        bias = net.profile_bias((self.profile,))[0]
        extra = net.profile_bias(PROFILES)
        bins = np.concatenate([r[0] for _, r in chunk])
        glob = np.concatenate([r[1] for _, r in chunk])
        tgt = np.concatenate([r[2] for _, r in chunk])
        sxs, sls, sos, sas, srs = [], [], [], [], []
        with torch.no_grad():
            for i in range(0, len(bins), self.batch):
                xb, xg = net.inputs(bins[i:i + self.batch], glob[i:i + self.batch])
                n = len(xb)
                eo = ExtraOutputs(["trunkfinal"])
                pol = net.model(xb, xg, input_meta=bias.expand(n, -1), extra_outputs=eo)[0][0][:, 0, :]
                tf = eo.returned["trunkfinal"].flatten(2)
                t = torch.from_numpy(tgt[i:i + self.batch]).to(net.device)
                occupied = (xb[:, 1] + xb[:, 2]).reshape(n, -1) > 0
                pi = torch.softmax(pol[:, :361].masked_fill(occupied, float("-inf")), dim=1)
                top = torch.topk(pi, self.k, dim=1).indices
                hit = top == t[:, None]
                inside = hit.any(dim=1)
                cand = torch.cat([top, t[:, None]], dim=1)
                ok = torch.cat([torch.ones_like(top, dtype=torch.bool), ~inside[:, None]], dim=1)
                p = pi.gather(1, cand)
                ok &= p > 0
                act = torch.where(inside, hit.float().argmax(dim=1), torch.full_like(t, self.k))
                xs = tf.gather(2, cand[:, None, :].expand(-1, tf.shape[1], -1)).transpose(1, 2)
                lr = []
                for j in range(len(extra)):
                    pr = net.model(xb, xg, input_meta=extra[j].expand(n, -1))[0][0][:, 0, :]
                    pir = torch.softmax(pr[:, :361].masked_fill(occupied, float("-inf")), dim=1)
                    lr.append(torch.log(pir.gather(1, cand).clamp_min(1e-30)))
                sxs.append(xs.half().cpu().numpy())
                sls.append(torch.log(p.clamp_min(1e-30)).float().cpu().numpy())
                sos.append(ok.cpu().numpy())
                sas.append(act.cpu().numpy())
                srs.append(torch.stack(lr, dim=2).float().cpu().numpy())
        sx, sl, so, sa, sr = (np.concatenate(v) for v in (sxs, sls, sos, sas, srs))
        out, k = [], 0
        for gi, (_, _, tg, ply) in chunk:
            m = len(tg)
            out.append((gi, np.asarray(ply), sx[k:k + m], sl[k:k + m], so[k:k + m], sa[k:k + m], sr[k:k + m]))
            k += m
        return out


def stats(games: list[dict]) -> dict:
    """384 維特徵、rank_1k log π、八個段位設定 log π 各自的平均與標準差（全部有效候選點）。
    沒讀八個段位設定（沒有 ``sr``）時，那一項給 None。"""
    n, s1, s2 = 0, np.zeros(384), np.zeros(384)
    l1 = l2 = 0.0
    r1, r2 = np.zeros(8), np.zeros(8)
    has_r = all("sr" in g for g in games)
    for g in games:
        ok = g["so"]
        xg = g["sx"][ok].astype(np.float64)
        lg = g["sl"][ok].astype(np.float64)
        n += len(xg)
        s1, s2 = s1 + xg.sum(axis=0), s2 + (xg ** 2).sum(axis=0)
        l1, l2 = l1 + lg.sum(), l2 + (lg ** 2).sum()
        if has_r:
            rg = g["sr"][ok].astype(np.float64)
            r1, r2 = r1 + rg.sum(axis=0), r2 + (rg ** 2).sum(axis=0)

    def msd(a, b):
        m = a / n
        return m.astype(np.float32), (np.sqrt(np.clip(b / n - m ** 2, 0, None)) + 1e-6).astype(np.float32)

    mu, sd = msd(s1, s2)
    lm, ls = msd(np.array([l1]), np.array([l2]))
    rm, rs = msd(r1, r2) if has_r else (None, None)
    return {"mu": mu, "sd": sd, "lm": lm, "ls": ls, "rm": rm, "rs": rs}


def pack_v(games: list[dict], idx: np.ndarray, variant: str, st: dict, device) -> dict:
    """``tp.pack`` 的變體版：候選點特徵依變體加維度（標準化後存 float16）。"""
    X = (np.concatenate([games[i]["sx"] for i in idx]).astype(np.float32) - st["mu"]) / st["sd"]
    parts = [X]
    if variant == "temp":
        L = np.concatenate([games[i]["sl"] for i in idx]).astype(np.float32)
        parts.append(((L - st["lm"]) / st["ls"])[:, :, None])
    if variant in ("ranks", "ranks+phase"):
        R = np.concatenate([games[i]["sr"] for i in idx]).astype(np.float32)
        parts.append((R - st["rm"]) / st["rs"])
    X16 = np.concatenate(parts, axis=2).astype(np.float16)
    del parts, X
    if variant in ("phase", "ranks+phase"):
        ph = np.digitize(np.concatenate([games[i]["ply"] for i in idx]), PHASES)
        D = X16.shape[2]
        Y = np.zeros(X16.shape[:2] + (4 * D,), dtype=np.float16)
        Y[:, :, :D] = X16
        for q in range(3):
            m = ph == q
            Y[m, :, (q + 1) * D:(q + 2) * D] = X16[m]
        X16 = Y
    lens = np.array([len(games[i]["sa"]) for i in idx])
    return {"X": torch.from_numpy(X16).to(device),
            "LP": torch.from_numpy(np.concatenate([games[i]["sl"] for i in idx])).to(device),
            "OK": torch.from_numpy(np.concatenate([games[i]["so"] for i in idx])).to(device),
            "A": torch.from_numpy(np.concatenate([games[i]["sa"] for i in idx]).astype(np.int64)).to(device),
            "game": torch.from_numpy(np.repeat(np.arange(len(idx)), lens)).to(device)}
