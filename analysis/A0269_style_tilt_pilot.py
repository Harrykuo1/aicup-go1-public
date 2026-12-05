"""每位候選一個「下棋偏好」的指數傾斜走子模型：讀棋、擬合與計分的共用函式。

模型：p_c(m | s) ∝ π(m | s)·exp(u_c · x(s, m))，只在 S(s)＝「π 前 K 名空點 ∪ 實下點」上正規化。π＝KataGo Human SL
（rank_1k）的走子機率；x＝主幹最後一層在 m 點的 384 維特徵（標準化）；u_c 用 L-BFGS 最大化候選參考盤自己手的平均
對數概似 − (λ/2)‖u‖²；分數＝題目那盤 Σ_t log p_{u_c}(m_t | s_t)。`TiltReader`、`pack`、`fit`、`score` 供其他 tilt 成員共用。
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))


from aicup_go.player.kg_head import MoveReader

csv.field_size_limit(sys.maxsize)
K = 16
CHUNK = 8192


# ---- 讀棋：MoveReader 多存每手 π 前 K 名空點（＋實下點）的特徵與 log π --------------------------------

class TiltReader(MoveReader):
    """``iter_games`` 每盤給 (index, (moves, 768) 的 h＋dev, plies, 候選點特徵 (moves, K+1, 384) float16,
    log π (moves, K+1), 有效與否 (moves, K+1), 實下點在第幾格 (moves,))。前 K 名不含實下點時，實下點放第 K 格。"""

    def __init__(self, k: int = K, layer: str = "trunkfinal", **kw) -> None:
        super().__init__(**kw)
        self.k = k
        self.layer = layer  # 候選點特徵取哪一層（預設主幹最後一層；例如 "rconv10.out"）

    def _read(self, chunk):
        from katago.train.model_pytorch import ExtraOutputs

        net = self.net()
        bias = net.profile_bias((self.profile,))[0]
        bins = np.concatenate([r[0] for _, r in chunk])
        glob = np.concatenate([r[1] for _, r in chunk])
        tgt = np.concatenate([r[2] for _, r in chunk])
        rows, sxs, sls, sos, sas = [], [], [], [], []
        with torch.no_grad():
            for i in range(0, len(bins), self.batch):
                xb, xg = net.inputs(bins[i:i + self.batch], glob[i:i + self.batch])
                eo = ExtraOutputs([self.layer])
                pol = net.model(xb, xg, input_meta=bias.expand(len(xb), -1),
                                extra_outputs=eo)[0][0][:, 0, :]
                tf = eo.returned[self.layer].flatten(2)
                t = torch.from_numpy(tgt[i:i + self.batch]).to(net.device)
                n = len(t)
                h = tf[torch.arange(n, device=net.device), :, t]
                occupied = (xb[:, 1] + xb[:, 2]).reshape(n, -1) > 0
                pi = torch.softmax(pol[:, :361].masked_fill(occupied, float("-inf")), dim=1)
                expect = (tf * pi[:, None, :]).sum(dim=2)
                rows.append(torch.cat([h, h - expect], dim=1).float().cpu().numpy())
                top = torch.topk(pi, self.k, dim=1).indices
                hit = top == t[:, None]
                inside = hit.any(dim=1)
                cand = torch.cat([top, t[:, None]], dim=1)
                ok = torch.cat([torch.ones_like(top, dtype=torch.bool), ~inside[:, None]], dim=1)
                p = pi.gather(1, cand)
                ok &= p > 0
                act = torch.where(inside, hit.float().argmax(dim=1), torch.full_like(t, self.k))
                xs = tf.gather(2, cand[:, None, :].expand(-1, tf.shape[1], -1)).transpose(1, 2)
                sxs.append(xs.half().cpu().numpy())
                sls.append(torch.log(p.clamp_min(1e-30)).float().cpu().numpy())
                sos.append(ok.cpu().numpy())
                sas.append(act.cpu().numpy())
        x, sx, sl = np.concatenate(rows), np.concatenate(sxs), np.concatenate(sls)
        so, sa = np.concatenate(sos), np.concatenate(sas)
        out, k = [], 0
        for gi, (_, _, tg, ply) in chunk:
            m = len(tg)
            out.append((gi, x[k:k + m], ply, sx[k:k + m], sl[k:k + m], so[k:k + m], sa[k:k + m]))
            k += m
        return out


# ---- 傾斜模型：擬合與計分 ----------------------------------------------------------------------------

def pack(games: list[dict], idx: np.ndarray, mu: np.ndarray, sd: np.ndarray, device,
         W: np.ndarray | None = None) -> dict:
    X = np.concatenate([games[i]["sx"] for i in idx]).astype(np.float32)
    X = (X - mu) / sd
    if W is not None:
        X = X @ W
    X = X.astype(np.float16)
    lens = np.array([len(games[i]["sa"]) for i in idx])
    return {"X": torch.from_numpy(X).to(device),
            "LP": torch.from_numpy(np.concatenate([games[i]["sl"] for i in idx])).to(device),
            "OK": torch.from_numpy(np.concatenate([games[i]["so"] for i in idx])).to(device),
            "A": torch.from_numpy(np.concatenate([games[i]["sa"] for i in idx]).astype(np.int64)).to(device),
            "game": torch.from_numpy(np.repeat(np.arange(len(idx)), lens)).to(device)}


def objective(P: dict, owner_move: torch.Tensor, U: torch.Tensor, cnt: torch.Tensor, lam: float
              ) -> tuple[torch.Tensor, torch.Tensor]:
    """負的「每位候選平均對數概似」總和 ＋ (λ/2)‖U‖²，與它對 U 的梯度（解析式，分塊算）。"""
    C = U.shape[0]
    ll_c = torch.zeros(C, dtype=torch.float64, device=U.device)
    g = torch.zeros_like(U)
    n = P["X"].shape[0]
    ar = torch.arange(CHUNK, device=U.device)
    for i in range(0, n, CHUNK):
        X = P["X"][i:i + CHUNK].float()
        m = X.shape[0]
        ow = owner_move[i:i + CHUNK]
        uc = U[ow]
        z = torch.einsum("msd,md->ms", X, uc) + P["LP"][i:i + CHUNK]
        z = z.masked_fill(~P["OK"][i:i + CHUNK], float("-inf"))
        lse = torch.logsumexp(z, dim=1)
        a = P["A"][i:i + CHUNK]
        ll = z[ar[:m], a] - lse
        p = torch.softmax(z, dim=1)
        gm = X[ar[:m], a] - torch.einsum("ms,msd->md", p, X)
        w = (1.0 / cnt[ow])[:, None]
        ll_c.index_add_(0, ow, ll.double())
        g.index_add_(0, ow, gm * w)
    obj = -(ll_c / cnt.double()).sum() + lam / 2 * (U.double() ** 2).sum()
    return obj, -g + lam * U


def fit(P: dict, owner_move: torch.Tensor, C: int, lam: float) -> torch.Tensor:
    D = P["X"].shape[2]
    U = torch.zeros(C, D, device=P["X"].device, dtype=torch.float32, requires_grad=True)
    cnt = torch.bincount(owner_move, minlength=C).float()
    opt = torch.optim.LBFGS([U], lr=1.0, max_iter=300, tolerance_grad=1e-6, tolerance_change=1e-9,
                            history_size=20, line_search_fn="strong_wolfe")

    def closure():
        with torch.no_grad():
            obj, grad = objective(P, owner_move, U, cnt, lam)
        U.grad = grad
        return obj.float()

    opt.step(closure)
    return U.detach()


def score(Q: dict, ngames: int, U: torch.Tensor) -> np.ndarray:
    """每盤題目在每位候選的模型下的對數概似總和：(題目盤數, 候選數)。"""
    C = U.shape[0]
    out = torch.zeros(ngames, C, dtype=torch.float64, device=U.device)
    n = Q["X"].shape[0]
    ar = torch.arange(CHUNK, device=U.device)
    for i in range(0, n, CHUNK):
        X = Q["X"][i:i + CHUNK].float()
        m = X.shape[0]
        z = torch.einsum("msd,cd->msc", X, U) + Q["LP"][i:i + CHUNK][:, :, None]
        z = z.masked_fill(~Q["OK"][i:i + CHUNK][:, :, None], float("-inf"))
        ll = z[ar[:m], Q["A"][i:i + CHUNK]] - torch.logsumexp(z, dim=1)
        out.index_add_(0, Q["game"][i:i + CHUNK], ll.double())
    return out.cpu().numpy()
