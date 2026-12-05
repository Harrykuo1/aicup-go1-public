"""共用的「參考棋 → 走子偏好」模型：用大量訓練棋手學一個共用模型，每位候選只換參考棋彙整出的偏好向量。

模型：p(m | s, c) ∝ π(m | s)·exp(g(x(s, m), v_c))，只在 π 前 16 名空點 ∪ 實下點上正規化（π、x 同 tilt 成員）。v_c＝候選
參考棋每一手「實下點的 x − 依 π 加權的平均 x」的平均除以標準差（每池只用自己的候選棋），另加三個純量；g 是 ``bilinear``
（秩 r 的雙線性）或 ``mlp``（再加一個兩層網路），見 ``PrefModel``。損失＝批內 B 位棋手互為候選的交叉熵＋γ·真主人模型下
每手的負對數概似。子指令：``read``（訓練棋手的讀數，分塊可續跑）、``train``（→ ``model.pt``）、``official``（官方候選
留一盤的矩陣 ``pref.npz``）、``test``（正式題的矩陣 ``pref_test.npz``）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import A0269_style_tilt_pilot as tp
from A0271_style_tilt_official import numerics, say

K = tp.K  # 16：π 前幾名
S = K + 1  # 每手的格子數（前 16 名＋實下點）
D = 384
CUTS = (60, 160)  # 三段：手數 < 60、60～159、≥ 160（同 kg_head.game_average 的切法）
# 估磁碟量用：final 角色 K-head 讀棋 11,739,298 手 ÷ 110,240 盤（ply < 250 的自己的手）
MOVES_PER_GAME = 106.5
BYTES_PER_MOVE = S * D * 2 + S * 4 + S + 1 + 2  # sx fp16、sl fp32、so、sa int8、ply int16
BYTES_PER_GAME = (3 * D + 9 + 2 * D + 1) * 8 + 4  # 彙整量（float64）＋手數
KHEAD_FINAL = {"games": 16, "players": 3000, "val": 200, "seed": 0, "extra": -1}
FINAL_MASK = "ae450c2064c76df34378b11784d1d24bde068c9b94dab52cc41fcea3be558582"
FOLDS, KS, NSPLITS = list(range(10)), [1, 2, 3, 5], 3
BUDGET = 96 * 2 ** 20  # 算分時一個區塊最多幾個 (手, 格, 候選, 隱藏) 元素（fp32 約 384 MB）
T_MAX = 125  # ply < 250 的自己的手最多 125 手


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


# ---- 每盤的彙整量（參考棋 → 偏好向量；標準化用的總和）------------------------------------------------

def game_summary(sx: np.ndarray, sl: np.ndarray, so: np.ndarray, sa: np.ndarray, ply: np.ndarray) -> dict:
    """一盤（float64）：三段各自的「實下點 x − 加權平均 x」總和 dsum (3, D)（原始刻度）與手數 dcnt (3,)；
    log π 的同樣差 lsum (3,)；實下點在第 17 格（不在前 16 名）的手數 o17 (3,)；有效格子 x 的總和 s1、平方和 s2、
    個數 sn（訓練棋手的平均與標準差）。實下點那格無效（π 下溢成 0）的手不算。"""
    out = {"dsum": np.zeros((3, D)), "dcnt": np.zeros(3), "lsum": np.zeros(3), "o17": np.zeros(3),
           "s1": np.zeros(D), "s2": np.zeros(D), "sn": np.zeros(())}
    if len(sa) == 0:
        return out
    sa = sa.astype(np.int64)
    ar = np.arange(len(sa))
    keep = so[ar, sa]
    X = sx.astype(np.float64)
    v = X[so]
    out["s1"], out["s2"], out["sn"] = v.sum(axis=0), (v * v).sum(axis=0), np.asarray(float(len(v)))
    X, L, M, A, P = X[keep], sl[keep].astype(np.float64), so[keep], sa[keep], np.asarray(ply)[keep]
    if len(A) == 0:
        return out
    lp = np.where(M, L, -np.inf)
    w = np.exp(lp - lp.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    ar = np.arange(len(A))
    d = X[ar, A] - np.einsum("ts,tsd->td", w, X)
    dl = L[ar, A] - (w * np.where(M, L, 0.0)).sum(axis=1)
    ph = np.digitize(P, CUTS)
    for k in range(3):
        m = ph == k
        out["dsum"][k] = d[m].sum(axis=0)
        out["dcnt"][k] = m.sum()
        out["lsum"][k] = dl[m].sum()
        out["o17"][k] = (A[m] == K).sum()
    return out


SUMMARY_KEYS = ("dsum", "dcnt", "lsum", "o17", "s1", "s2", "sn")


def stack_summaries(per: list[dict]) -> dict:
    return {k: np.stack([p[k] for p in per]) for k in SUMMARY_KEYS}


def norm_stats(summ: dict, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """這些盤所有有效格子的平均與標準差（逐維；同 ``style_tilt_official.pool_stats`` 的 raw384：sd 加 1e-6）。"""
    n = float(summ["sn"][idx].sum())
    mu = summ["s1"][idx].sum(axis=0) / n
    sd = np.sqrt(np.clip(summ["s2"][idx].sum(axis=0) / n - mu * mu, 0, None)) + 1e-6
    return mu.astype(np.float32), sd.astype(np.float32)


def cand_inputs(summ: dict, refs: list[np.ndarray], sd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每位候選的參考盤（盤的編號）→ 偏好向量 V (C, D)（除以標準差）與三個純量 E (C, 3)。"""
    C = len(refs)
    V, E = np.zeros((C, D), np.float32), np.zeros((C, 3), np.float32)
    for j, r in enumerate(refs):
        n = float(summ["dcnt"][r].sum())
        if n <= 0:
            E[j, 2] = math.log(1 / 1000)
            continue
        V[j] = summ["dsum"][r].sum(axis=(0, 1)) / n / sd
        E[j] = (summ["lsum"][r].sum() / n, summ["o17"][r].sum() / n, math.log(n / 1000))
    return V, E


# ---- 共用模型 ------------------------------------------------------------------------------------------

class PrefModel(nn.Module):
    """g(x, v)：每個格子一個分數，加在 log π 上。a＝P·x＋E_s·[log π ÷ 5, 手數 ÷ 250]、b＝Q·v＋E_c·[三個純量]（都是
    r 維）；``bilinear``：g＝Σ_j s_j·a_j·b_j；``mlp``：再加 w2·GELU(W1i·(a⊙b)＋W1a·a＋W1b·b＋c)（寬 H）。s、w2 初始
    為 0，一開始 g＝0（＝π）。"""

    def __init__(self, arm: str, r: int, hidden: int) -> None:
        super().__init__()
        if arm not in ("mlp", "bilinear"):
            raise SystemExit(f"arm {arm}")
        self.arm, self.r, self.hidden = arm, r, hidden
        self.P = nn.Linear(D, r, bias=False)
        self.Es = nn.Linear(2, r, bias=False)
        self.Q = nn.Linear(D, r, bias=False)
        self.Ec = nn.Linear(3, r, bias=False)
        self.s = nn.Parameter(torch.zeros(r))
        if arm == "mlp":
            self.W1i = nn.Linear(r, hidden, bias=False)
            self.W1a = nn.Linear(r, hidden, bias=True)
            self.W1b = nn.Linear(r, hidden, bias=False)
            self.w2 = nn.Parameter(torch.zeros(hidden))

    def config(self) -> dict:
        return {"arm": self.arm, "r": self.r, "hidden": self.hidden}

    def slot_feats(self, X: torch.Tensor, LP: torch.Tensor, PH: torch.Tensor) -> torch.Tensor:
        """X (..., S, D) 已標準化、LP (..., S)、PH (...) 手數 ÷ 250 → a (..., S, r)。"""
        ex = torch.stack([LP.clamp_min(-20.0) / 5.0, PH[..., None].expand_as(LP)], dim=-1)
        return self.P(X) + self.Es(ex)

    def cand_feats(self, V: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
        return self.Q(V) + self.Ec(E)

    def g(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """a (N, S, r)、b (C, r) → (N, S, C)。"""
        out = torch.einsum("nsr,cr->nsc", a, b * self.s)
        if self.arm == "mlp":
            N, s_, r = a.shape
            C, H = b.shape[0], self.hidden
            M = (b[:, None, :] * self.W1i.weight[None, :, :]).reshape(C * H, r)  # (C·H, r)
            pre = (a.reshape(N * s_, r) @ M.T).reshape(N, s_, C, H)
            pre = pre + self.W1a(a)[:, :, None, :] + self.W1b(b)[None, None, :, :]
            out = out + F.gelu(pre) @ self.w2
        return out


def n_params(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters()))


def weights_sha(m: nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(m.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def pad_block(parts: list[tuple], mu: torch.Tensor, sd: torch.Tensor, device) -> dict:
    """每盤 (sx, sl, so, sa, ply) 補齊成 (G, T, S, …)。補齊的手、實下點那格無效的手 MV＝False（算分當 0），
    並給它一個有效的格子（第 0 格、log π 0、實下點指向它），避免 −inf 進到梯度。"""
    G = len(parts)
    T = max(1, max(len(p[3]) for p in parts))
    X = np.zeros((G, T, S, D), np.float16)
    LP = np.zeros((G, T, S), np.float32)
    OK = np.zeros((G, T, S), bool)
    A = np.zeros((G, T), np.int64)
    PH = np.zeros((G, T), np.float32)
    for i, (sx, sl, so, sa, ply) in enumerate(parts):
        n = len(sa)
        X[i, :n], LP[i, :n], OK[i, :n], A[i, :n] = sx, sl, so, sa
        PH[i, :n] = np.asarray(ply, np.float32) / 250.0
    MV = np.take_along_axis(OK, A[..., None], axis=2)[..., 0]
    bad = ~MV
    OK[bad, 0], LP[bad, 0], A[bad] = True, 0.0, 0
    xt = (torch.from_numpy(X).to(device).float() - mu) / sd
    a1 = torch.from_numpy(A).to(device)
    return {"X": xt, "LP": torch.from_numpy(LP).to(device), "OK": torch.from_numpy(OK).to(device),
            "A1": torch.arange(S, device=device) == a1[..., None], "PH": torch.from_numpy(PH).to(device),
            "MV": torch.from_numpy(MV).to(device)}


def block_ll(model: PrefModel, a: torch.Tensor, blk: dict, b: torch.Tensor) -> torch.Tensor:
    """a＝slot_feats (G, T, S, r)、b (C, r) → 每盤在每位候選模型下的對數概似總和 (G, C)。"""
    G, T = a.shape[:2]
    z = model.g(a.reshape(G * T, S, -1), b).reshape(G, T, S, -1) + blk["LP"][..., None]
    z = z.masked_fill(~blk["OK"][..., None], float("-inf"))
    lse = torch.logsumexp(z, dim=2)
    zero = torch.zeros((), device=z.device)
    za = torch.where(blk["A1"][..., None], z, zero).sum(dim=2)
    return torch.where(blk["MV"][..., None], za - lse, zero).sum(dim=1)


@torch.no_grad()
def score_games(model: PrefModel, get, n_games: int, V: np.ndarray, E: np.ndarray, mu, sd, device,
                budget: int = BUDGET) -> np.ndarray:
    """``get(i)``＝第 i 盤 (sx, sl, so, sa, ply)；每盤在每位候選（V、E）模型下的對數概似總和 (n_games, C) float64。
    分塊只為了顯存（每盤、每位候選各自獨立）；分塊方式只由盤的手數與候選數決定，同一台機器重跑逐位相同。"""
    b = model.cand_feats(torch.from_numpy(V).to(device), torch.from_numpy(E).to(device))
    C = b.shape[0]
    per = S * (model.hidden if model.arm == "mlp" else 1)
    cc = int(min(C, max(1, budget // (per * T_MAX))))
    mv_cap = max(T_MAX, budget // (per * cc))
    out = np.zeros((n_games, C))
    i = 0
    while i < n_games:
        parts, tmax = [get(i)], max(1, len(get(i)[3]))
        j = i + 1
        while j < n_games and (len(parts) + 1) * max(tmax, len(get(j)[3])) <= mv_cap:
            parts.append(get(j))
            tmax = max(tmax, len(get(j)[3]))
            j += 1
        blk = pad_block(parts, mu, sd, device)
        a = model.slot_feats(blk["X"], blk["LP"], blk["PH"])
        for lo in range(0, C, cc):
            out[i:j, lo:lo + cc] = block_ll(model, a, blk, b[lo:lo + cc]).double().cpu().numpy()
        del blk, a
        i = j
    return out


def load_models(items: list[str], device) -> dict:
    out = {}
    for it in items:
        name, _, path = it.partition("=")
        if not name or not path:
            raise SystemExit(f"--model {it}：要 名字=路徑")
        ck = torch.load(path, map_location=device, weights_only=True)
        m = PrefModel(**ck["config"]).to(device)
        m.load_state_dict(ck["state"])
        m.eval()
        out[name] = {"model": m, "mu": ck["mu"].to(device), "sd": ck["sd"].to(device), "path": path,
                     "sha256": sha_file(Path(path)), "weights sha256": weights_sha(m), "config": ck["config"]}
    return out


# ---- read：訓練棋手的盤（分塊、可續跑）----------------------------------------------------------------

def chunk_ranges(n: int, size: int) -> list[tuple[int, int]]:
    return [(lo, min(n, lo + size)) for lo in range(0, n, size)]


def chunk_name(role: str, lo: int, hi: int) -> str:
    return f"{role}{lo:05d}-{hi:05d}"


def estimate(games: int, gps: float) -> dict:
    moves = games * MOVES_PER_GAME
    return {"games": games, "own moves (est.)": int(moves),
            "disk GB (est.)": round((moves * BYTES_PER_MOVE + games * BYTES_PER_GAME) / 1e9, 2),
            "read hours at games/s": {str(gps): round(games / gps / 3600, 2)}}


def build_plan(a, old: dict | None) -> dict:
    """final 角色的 K-head 名單（``kg_head.choose_players``，設定見 ``KHEAD_FINAL``）→ 前 players 位訓練、前 val 位
    val，每人抽 games 盤（逐人固定的亂數，之後加人不會改到已經抽好的人）。要載入整個訓練語料（約 3 GB）。"""
    from collections import Counter

    from aicup_go.bench.roles import load_role, mask_fingerprint
    from aicup_go.common.repro import derive_seed
    from aicup_go.player.kg_head import choose_players

    t0 = time.time()
    _, corpus, mask = load_role(a.config, a.data, a.role)
    fp = mask_fingerprint(mask)
    if a.role == "final" and fp != FINAL_MASK:
        raise SystemExit(f"final 角色的 mask {fp[:12]}… 和 K-head 讀棋的 {FINAL_MASK[:12]}… 不同")
    kh = KHEAD_FINAL
    train, val = choose_players(corpus, mask, kh["games"], kh["players"], kh["val"], kh["seed"], kh["extra"])
    plan: dict = {"mask_sha256": fp, "available": {"t": len(train), "v": len(val)}, "t": [], "v": []}
    for role, groups, n in (("t", train, a.players), ("v", val, a.val)):
        if n > len(groups):
            raise SystemExit(f"{role}：要 {n} 人，名單只有 {len(groups)} 人")
        for i in range(n):
            rng = np.random.default_rng(derive_seed(a.seed, "a0286-games", role, i))
            rows = np.sort(rng.choice(groups[i], a.games, replace=False))
            lev = Counter(corpus.level[int(r)] for r in groups[i]).most_common(1)[0][0]
            plan[role].append({"player": corpus.player_id[int(rows[0])], "level": lev,
                               "rows": [int(r) for r in rows],
                               "games": [[corpus.sgf[int(r)], corpus.color[int(r)]] for r in rows]})
    del corpus
    if old is not None:
        for role in ("t", "v"):
            if plan[role][:len(old[role])] != old[role]:
                raise SystemExit(f"新抽的 {role} 名單和舊的 plan.json 前段不同（設定變了？）")
    say(f"抽好名單：訓練 {a.players} 人、val {a.val} 人 × {a.games} 盤（載入語料與抽盤 {time.time() - t0:.0f} 秒）")
    return plan


def read_chunk(reader, games: list[list[str]]) -> dict:
    per: list = [None] * len(games)
    for gi, _x, ply, sx, sl, so, sa in reader.iter_games([(g[0], g[1]) for g in games]):
        per[gi] = (sx.astype(np.float16), sl.astype(np.float32), so, sa.astype(np.int8),
                   np.asarray(ply).astype(np.int16))
    empty = (np.zeros((0, S, D), np.float16), np.zeros((0, S), np.float32), np.zeros((0, S), bool),
             np.zeros(0, np.int8), np.zeros(0, np.int16))
    per = [x if x is not None else empty for x in per]
    arrays = {k: np.concatenate([x[i] for x in per]) for i, k in enumerate(("sx", "sl", "so", "sa", "ply"))}
    arrays["glen"] = np.array([len(x[3]) for x in per], np.int32)
    arrays.update(stack_summaries([game_summary(*x) for x in per]))
    return arrays


def cmd_read(a) -> int:
    root = ROOT / a.out if not Path(a.out).is_absolute() else Path(a.out)
    total = (a.players + a.val) * a.games
    est = estimate(total, 5.6)
    say("估計（全部要讀的）：" + json.dumps(est, ensure_ascii=False))
    if a.dry_run:
        return 0
    if a.games > KHEAD_FINAL["games"]:
        raise SystemExit(f"--games 最多 {KHEAD_FINAL['games']}（K-head 名單每人抽好的盤數）")
    reader = tp.TiltReader(k=K, processes=a.processes)
    meta = {"script": "A0286 read", "role": a.role, "config": a.config, "data": a.data, "khead list": KHEAD_FINAL,
            "seed": a.seed, "games": a.games, "chunk players": a.chunk_players, "K": K, "reader": reader.params()}
    root.mkdir(parents=True, exist_ok=True)
    mpath, ppath = root / "meta.json", root / "plan.json"
    if mpath.exists():
        got = json.loads(mpath.read_text(encoding="utf-8"))
        if got != meta:
            raise SystemExit(f"{mpath} 的設定和這次不同：{got} ≠ {meta}")
    else:
        write_json(mpath, meta)
    old = json.loads(ppath.read_text(encoding="utf-8")) if ppath.exists() else None
    if old is None or len(old["t"]) < a.players or len(old["v"]) < a.val:
        plan = build_plan(a, old)
        tmp = ppath.with_suffix(".tmp")
        tmp.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, ppath)
    else:
        plan = old
    jobs = [(role, lo, hi) for role, n in (("t", a.players), ("v", a.val)) for lo, hi in chunk_ranges(n, a.chunk_players)]
    todo = []
    for role, lo, hi in jobs:
        d = root / "chunks" / chunk_name(role, lo, hi)
        rows = [pl["rows"] for pl in plan[role][lo:hi]]
        if (d / "done.json").exists():
            if json.loads((d / "done.json").read_text(encoding="utf-8"))["rows"] != rows:
                raise SystemExit(f"{d}：已讀的盤和 plan.json 不同")
            continue
        todo.append((role, lo, hi, rows))
    left = estimate(sum(len(r) * a.games for *_, r in todo), 5.6)
    free = shutil.disk_usage(root).free / 1e9
    say(f"還沒讀的 {len(todo)}／{len(jobs)} 塊：{left['games']} 盤、約 {left['disk GB (est.)']} GB；硬碟剩 {free:.0f} GB")
    if free - left["disk GB (est.)"] < a.min_free_gb:
        raise SystemExit(f"讀完會剩不到 {a.min_free_gb} GB（--min-free-gb）")
    t_all = time.time()
    for role, lo, hi, rows in todo:
        name = chunk_name(role, lo, hi)
        games = [g for pl in plan[role][lo:hi] for g in pl["games"]]
        t0 = time.time()
        arrays = read_chunk(reader, games)
        sec = time.time() - t0
        tmp = root / "chunks" / f"{name}.tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        for k, v in arrays.items():
            np.save(tmp / f"{k}.npy", v)
        info = {"role": role, "players": [lo, hi], "rows": rows, "games": len(games), "moves": len(arrays["sa"]),
                "games without own move": int((arrays["glen"] == 0).sum()), "seconds": round(sec, 1),
                "games per second": round(len(games) / max(sec, 1e-9), 2), "sha256 sx": sha_file(tmp / "sx.npy")}
        write_json(tmp / "done.json", info)
        os.replace(tmp, root / "chunks" / name)
        say(f"{name}：{len(games)} 盤、{info['moves']} 手、{sec:.0f} 秒（{info['games per second']} 盤／秒）")
        if (ROOT / "runs" / "YIELD").exists():
            say("runs/YIELD 存在：讀完這塊就停（再跑同一個指令會接著讀）")
            return 1
    done = [json.loads((root / "chunks" / chunk_name(r, lo, hi) / "done.json").read_text(encoding="utf-8"))
            for r, lo, hi in jobs]
    du = sum(f.stat().st_size for f in (root / "chunks").rglob("*.npy"))
    summary = {"players": a.players, "val": a.val, "games": sum(x["games"] for x in done),
               "own moves": sum(x["moves"] for x in done), "disk GB": round(du / 1e9, 2),
               "moves per game": round(sum(x["moves"] for x in done) / max(1, sum(x["games"] for x in done)), 1),
               "this run seconds": round(time.time() - t_all, 1),
               "games per second (chunks read now)": round(sum(len(r) * a.games for *_, r in todo)
                                                          / max(time.time() - t_all, 1e-9), 2) if todo else None}
    write_json(root / f"read-{a.players}-{a.val}.json", summary)
    say("讀完：" + json.dumps(summary, ensure_ascii=False))
    return 0


class Store:
    """read 的輸出：前 ``players`` 位訓練棋手（編號 0～players−1）與前 ``val`` 位 val 棋手（接在後面）的每盤讀數。
    大的 sx 用 memmap；彙整量全部載入。"""

    def __init__(self, root: Path, players: int, val: int) -> None:
        from aicup_go.bench.scoring import LEVEL_INDEX

        self.root = Path(root)
        self.meta = json.loads((self.root / "meta.json").read_text(encoding="utf-8"))
        plan = json.loads((self.root / "plan.json").read_text(encoding="utf-8"))
        ng = self.meta["games"]
        self.src, loc, summ, glen, owner, self.level, self.done = [], [], [], [], [], [], {}
        base = 0
        for role, n in (("t", players), ("v", val)):
            if n > len(plan[role]):
                raise SystemExit(f"{self.root}：{role} 只抽了 {len(plan[role])} 人（要 {n}）")
            self.level += [LEVEL_INDEX[pl["level"]] for pl in plan[role][:n]]
            for lo, hi in chunk_ranges(n, self.meta["chunk players"]):
                d = self.root / "chunks" / chunk_name(role, lo, hi)
                if not (d / "done.json").exists():
                    raise SystemExit(f"{d} 還沒讀（先跑 read，同樣的 --players／--val）")
                self.done[d.name] = json.loads((d / "done.json").read_text(encoding="utf-8"))
                ci = len(self.src)
                self.src.append({k: np.load(d / f"{k}.npy", mmap_mode="r") for k in ("sx", "sl", "so", "sa", "ply")})
                gl = np.load(d / "glen.npy").astype(np.int64)
                off = np.concatenate([[0], np.cumsum(gl)[:-1]])
                loc += [(ci, int(o), int(m)) for o, m in zip(off, gl)]
                glen.append(gl)
                summ.append({k: np.load(d / f"{k}.npy") for k in SUMMARY_KEYS})
                owner.append(np.repeat(np.arange(base + lo, base + hi), ng))
            base += n
        self.n_train, self.n_val, self.loc = players, val, loc
        self.glen, self.owner = np.concatenate(glen), np.concatenate(owner)
        self.summ = {k: np.concatenate([s[k] for s in summ]) for k in SUMMARY_KEYS}
        self.level = np.asarray(self.level)
        self.player_games = [np.flatnonzero(self.owner == p) for p in range(players + val)]

    def parts(self, i: int) -> tuple:
        ci, o, m = self.loc[i]
        s = self.src[ci]
        return s["sx"][o:o + m], s["sl"][o:o + m], s["so"][o:o + m], s["sa"][o:o + m].astype(np.int64), s["ply"][o:o + m]

    def data_id(self) -> str:
        """這份訓練資料的指紋（每塊 done.json 的 sx 雜湊與盤）。"""
        h = hashlib.sha256(json.dumps([self.meta, sorted(self.done.items())], sort_keys=True).encode())
        return h.hexdigest()


# ---- train：共用模型 ------------------------------------------------------------------------------------

def draw_players(rng: np.random.Generator, tr: np.ndarray, by_level: dict, B: int, same_p: float) -> np.ndarray:
    """B 位不重複的訓練棋手；機率 same_p 的批次先從同一段位抽（段位照人數加權），不夠再從其他人補。"""
    if rng.random() < same_p:
        levs = sorted(by_level)
        w = np.array([len(by_level[lv]) for lv in levs], float)
        pool = by_level[levs[int(rng.choice(len(levs), p=w / w.sum()))]]
        pick = rng.choice(pool, min(B, len(pool)), replace=False)
        if len(pick) < B:
            pick = np.concatenate([pick, rng.choice(np.setdiff1d(tr, pick), B - len(pick), replace=False)])
        return pick
    return rng.choice(tr, B, replace=False)


def subsample(part: tuple, m: int, rng: np.random.Generator) -> tuple:
    n = len(part[3])
    if not m or n <= m:
        return part
    idx = np.sort(rng.choice(n, m, replace=False))
    return tuple(np.asarray(x)[idx] for x in part)


def val_episodes(st: Store, seed: int, folds: int = 3, refs: int = 9) -> tuple[np.ndarray, list[np.ndarray]]:
    """每位 val 棋手（逐人固定的亂數排列）：前 folds 盤當題、接著 refs 盤當參考（題和參考不重疊）。"""
    from aicup_go.common.repro import derive_seed

    tg, rf = [], []
    for i in range(st.n_val):
        g = st.player_games[st.n_train + i]
        perm = np.random.default_rng(derive_seed(seed, "a0286-val", i)).permutation(g)
        tg.append(perm[:folds])
        rf.append(np.sort(perm[folds:folds + refs]))
    return np.stack(tg), rf


def task_of(mats: np.ndarray) -> dict:
    """(折, 題, 候選)，第 i 題的正解是第 i 位 → exp(1 − 名次) 的平均、第一名命中率、每題分數。"""
    from A0259_official_check import ranks_of, task_score

    t = np.arange(mats.shape[1])
    per = np.stack([task_score(ranks_of(m, t)) for m in mats])
    top1 = np.stack([np.argmax(m, axis=1) == t for m in mats])
    return {"task": float(per.mean()), "top1": float(top1.mean()), "per": per.reshape(-1)}


def paired(x: np.ndarray, y: np.ndarray) -> dict:
    d = x - y
    se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
    return {"diff": float(d.mean()), "se": se}


def evaluate(model: PrefModel, st: Store, ep, mu: np.ndarray, sd: np.ndarray, device, tilt: bool) -> dict:
    from scipy.special import logsumexp

    from aicup_go.player.fusion import zscore_rows

    tg, rf = ep
    nv, nf = tg.shape
    mu_t, sd_t = torch.from_numpy(mu).to(device), torch.from_numpy(sd).to(device)
    V, E = cand_inputs(st.summ, rf, sd)
    flat = tg.T.reshape(-1)  # 折優先：第 f 折是第 f·nv～(f+1)·nv 列
    model.eval()
    ll = score_games(model, lambda i: st.parts(int(flat[i])), len(flat), V, E, mu_t, sd_t, device)
    model.train()
    mats = ll.reshape(nf, nv, nv)
    t = np.arange(nv)
    lsm = mats - logsumexp(mats, axis=2, keepdims=True)
    nmov = np.array([max(1, int(st.glen[int(g)])) for g in flat]).reshape(nf, nv)
    res = {"model": task_of(mats), "val disc loss": float(-lsm[:, t, t].mean()),
           "val gen loss (per move)": float(-(mats[:, t, t] / nmov).mean())}
    if tilt:
        games = {int(g): dict(zip(("sx", "sl", "so", "sa"), st.parts(int(g))[:4], strict=True))
                 for g in np.concatenate([flat, *rf])}
        ridx = np.concatenate(rf)
        P = tp.pack(games, ridx, mu, sd, device)
        om = torch.from_numpy(np.repeat(np.arange(nv), [len(r) for r in rf])).to(device)[P["game"]]
        U = tp.fit(P, om, nv, 0.3)
        del P
        Q = tp.pack(games, flat, mu, sd, device)
        tl = tp.score(Q, len(flat), U).reshape(nf, nv, nv)
        del Q
        fz = np.stack([zscore_rows(tl[f]) + zscore_rows(mats[f]) for f in range(nf)])
        res["tilt (lambda 0.3)"] = task_of(tl)
        res["tilt + model (z, equal)"] = task_of(fz)
        res["model minus tilt"] = paired(res["model"]["per"], res["tilt (lambda 0.3)"]["per"])
        res["tilt+model minus tilt"] = paired(res["tilt + model (z, equal)"]["per"], res["tilt (lambda 0.3)"]["per"])
    for v in res.values():
        if isinstance(v, dict):
            v.pop("per", None)
    return res


def cmd_train(a) -> int:
    from aicup_go.common.repro import derive_seed, env_snapshot, git_state

    numerics()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = ROOT / a.out if not Path(a.out).is_absolute() else Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    st = Store(ROOT / a.data if not Path(a.data).is_absolute() else Path(a.data), a.players, a.val)
    tr = np.arange(st.n_train)
    if a.batch * (2 if a.shuffle_owners else 1) > len(tr):
        raise SystemExit(f"--batch {a.batch} 太大：訓練棋手只有 {len(tr)} 人（打亂對照要兩倍）")
    mu, sd = norm_stats(st.summ, np.concatenate([st.player_games[p] for p in tr]))
    mu_t, sd_t = torch.from_numpy(mu).to(device), torch.from_numpy(sd).to(device)
    r = a.rank or (64 if a.arm == "mlp" else 80)
    torch.manual_seed(derive_seed(a.seed, "a0286-init"))
    model = PrefModel(a.arm, r, a.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    warm = max(1, min(200, a.steps // 10))

    def lr_at(s: int) -> float:
        return min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    rng = np.random.default_rng(derive_seed(a.seed, "a0286-batches"))
    by_level = {int(lv): tr[st.level[tr] == lv] for lv in np.unique(st.level[tr])}
    ep = val_episodes(st, a.seed) if st.n_val else None
    info: dict = {"args": vars(a), "data id": st.data_id(), "data meta": st.meta, "params": n_params(model),
                  "config": model.config(), "train players": st.n_train, "val players": st.n_val,
                  "train games": int(sum(len(st.player_games[p]) for p in tr)),
                  "players per level": {str(k): len(v) for k, v in by_level.items()},
                  "git": git_state(), "env": env_snapshot(), "log": [], "val": {}}
    say(f"{a.arm}：參數 {info['params']}、r {r}、訓練 {st.n_train} 人、val {st.n_val} 人、{a.steps} 步 × {a.batch} 人"
        f"（{device}，{torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu'}）")
    lab = torch.arange(a.batch, device=device)
    acc = {"loss": 0.0, "disc": 0.0, "gen": 0.0, "top1": 0.0, "n": 0}
    t0 = time.time()
    for step in range(1, a.steps + 1):
        pl = draw_players(rng, tr, by_level, a.batch, a.same_level)
        tg = []
        for p in pl:
            g = st.player_games[p]
            tg.append(int(rng.choice(g[st.glen[g] > 0])))
        # 對照：參考盤換成批外 B 位陌生人的（真主人的盤完全不在候選裡，否則模型會學成「最像的不是答案」）
        src = rng.choice(np.setdiff1d(tr, pl), a.batch, replace=False) if a.shuffle_owners else pl
        refs = []
        for j in range(a.batch):
            g = st.player_games[src[j]]
            g = g[g != tg[j]]
            refs.append(np.sort(rng.choice(g, min(int(rng.integers(a.ref_min, a.ref_max + 1)), len(g)), replace=False)))
        V, E = cand_inputs(st.summ, refs, sd)
        blk = pad_block([subsample(st.parts(t), a.max_moves, rng) for t in tg], mu_t, sd_t, device)
        b = model.cand_feats(torch.from_numpy(V).to(device), torch.from_numpy(E).to(device))
        Sm = block_ll(model, model.slot_feats(blk["X"], blk["LP"], blk["PH"]), blk, b)
        nm = blk["MV"].sum(dim=1).clamp_min(1)
        l_disc = F.cross_entropy(Sm, lab)
        l_gen = -(Sm.diagonal() / nm).mean()
        loss = l_disc + a.gen * l_gen
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
        sched.step()
        if not torch.isfinite(loss):
            raise SystemExit(f"第 {step} 步損失不是有限值")
        acc["loss"] += loss.item()
        acc["disc"] += l_disc.item()
        acc["gen"] += l_gen.item()
        acc["top1"] += (Sm.detach().argmax(dim=1) == lab).float().mean().item()
        acc["n"] += 1
        if step % a.log_every == 0 or step == a.steps:
            row = {"step": step, **{k: round(v / acc["n"], 5) for k, v in acc.items() if k != "n"},
                   "lr": round(sched.get_last_lr()[0], 7), "seconds": round(time.time() - t0, 1)}
            info["log"].append(row)
            say(f"第 {step} 步：損失 {row['loss']:.4f}（辨認 {row['disc']:.4f}、每手 {row['gen']:.4f}）、批內第一名 "
                f"{row['top1']:.3f}（隨機 {1 / a.batch:.3f}）、{row['seconds']:.0f} 秒")
            acc = {"loss": 0.0, "disc": 0.0, "gen": 0.0, "top1": 0.0, "n": 0}
        if ep is not None and (step % a.val_every == 0 or step == a.steps):
            v = evaluate(model, st, ep, mu, sd, device, tilt=step == a.steps and not a.no_tilt)
            info["val"][str(step)] = v
            say(f"val（{st.n_val} 選 1）第 {step} 步：" + json.dumps(v, ensure_ascii=False))
    info["train seconds"] = round(time.time() - t0, 1)
    info["weights sha256"] = weights_sha(model)
    ck = {"state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "config": model.config(),
          "mu": torch.from_numpy(mu), "sd": torch.from_numpy(sd),
          "meta": {"script": "A0286 train", "data id": st.data_id(), "weights sha256": info["weights sha256"],
                   "arm": a.arm, "seed": a.seed, "steps": a.steps, "shuffle owners": a.shuffle_owners}}
    torch.save(ck, out / "model.pt")
    info["model.pt sha256"] = sha_file(out / "model.pt")
    write_json(out / "train.json", info)
    (out / "SHA256SUMS").write_text(f"{info['model.pt sha256']}  model.pt\n", encoding="utf-8")
    say(f"寫好 {out}/model.pt（權重 {info['weights sha256'][:12]}…，檔案 {info['model.pt sha256'][:12]}…）")
    return 0


# ---- official／test：官方候選留一盤、真題 ----------------------------------------------------------------

def model_stats(M: dict, a, summ: dict, device) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """標準化用的平均與標準差：預設訓練棋手的（存在 model.pt）；--norm pool 用該池自己的候選棋（逐維）。"""
    if a.norm == "train":
        return M["mu"], M["sd"], M["sd"].cpu().numpy()
    mu, sd = norm_stats(summ, np.arange(len(summ["sn"])))
    return torch.from_numpy(mu).to(device), torch.from_numpy(sd).to(device), sd


def finish(out: Path, arrays: dict, fname: str, info: dict, models: dict) -> None:
    lines = []
    for name, arr in arrays.items():
        f = out / name / fname
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, **arr)
        h = sha_file(f)
        lines.append(f"{h}  {name}/{fname}")
        info.setdefault("outputs", {})[name] = {"file": str(f), "sha256": h}
        say(f"寫好 {f}（{h[:12]}…）")
    info["models"] = {n: {k: v for k, v in M.items() if k in ("path", "sha256", "weights sha256", "config")}
                      for n, M in models.items()}
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(out / "a0286.json", info)


def cmd_official(a) -> int:
    from A0259_official_check import POOLS, official_id, read_test_games, setup_pools, split_names
    from A0271_style_tilt_official import empty_game, load_cache, read_pool, save_cache

    from aicup_go.common.repro import git_state

    numerics()
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pools = tuple(x for x in POOLS if x in a.pools.split(","))
    if not pools or set(a.pools.split(",")) - set(POOLS):
        raise SystemExit(f"--pools {a.pools}")
    out = ROOT / a.out if not Path(a.out).is_absolute() else Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    models = load_models(a.model, device)
    full = read_test_games(Path(a.test_dir))
    splits = split_names(FOLDS, KS, NSPLITS)
    if a.sub:
        keep = {p: set(sorted({g.player_id for g in full[p]})[:a.sub]) for p in POOLS}
        full = {p: [g for g in full[p] if g.player_id in keep[p]] for p in POOLS}
    st = setup_pools({p: full[p] for p in POOLS}, splits)  # 切法同 style_tilt_official；每池各自算
    info: dict = {"script": "A0286_shared_pref_mlp.py official", "test dir": a.test_dir, "sub": a.sub, "norm": a.norm,
                  "pools computed": list(pools), "splits": splits, "cache": a.cache_dir or None,
                  "git": git_state(), "pools": {}}
    arrays: dict = {n: {} for n in models}
    for p in pools:
        cands, by = st["order"][p]
        n = len(cands)
        # 和 style_tilt_official 同設定（自己的手、最後一層、不加段位）的快取通用
        cmeta = {"script": "A0271", "test dir": a.test_dir, "pool": p, "sub": a.sub, "K": tp.K, "side": "own",
                 "layer": "trunkfinal", "ranks": False, "games": n * 10}
        cpath = Path(a.cache_dir) / f"{p}.npz" if a.cache_dir else None
        t0 = time.time()
        if cpath is not None and cpath.exists():
            games = load_cache(cpath, cmeta)
            none = sum(len(x["sa"]) == 0 for x in games)
        else:
            g, _ = read_pool(cands, by, a.processes)
            none = sum(x is None for x in g)
            games = [x if x is not None else empty_game() for x in g]
            if cpath is not None:
                cpath.parent.mkdir(parents=True, exist_ok=True)
                save_cache(cpath, games, cmeta)
        sec = time.time() - t0
        parts = [(x["sx"], x["sl"], x["so"], x["sa"].astype(np.int64), x["ply"]) for x in games]
        summ = stack_summaries([game_summary(*q) for q in parts])
        info["pools"][p] = {"candidates": n, "games": len(parts), "games without own move": int(none),
                            "read seconds": round(sec, 1), "score seconds": {}}
        say(f"{p}：{n} 位候選、{len(parts)} 盤，讀 {sec:.0f} 秒（沒有自己的手 {none} 盤）")
        gidx = np.arange(n * 10).reshape(n, 10)
        for name, M in models.items():
            mu_t, sd_t, sd = model_stats(M, a, summ, device)
            t1 = time.time()
            for s in splits:
                q = np.asarray(st["q"][(p, s)])
                qmask = np.zeros((n, 10), bool)
                qmask[np.arange(n)[:, None], q] = True
                V, E = cand_inputs(summ, [gidx[i][~qmask[i]] for i in range(n)], sd)
                qg = gidx[qmask].reshape(n, -1)  # 每列：候選 i 的題目各盤（同 style_tilt_official.split_matrix）
                flat = qg.reshape(-1)
                ll = score_games(M["model"], lambda i, flat=flat, parts=parts: parts[flat[i]], len(flat), V, E, mu_t, sd_t,
                                 device)
                m = ll.reshape(n, qg.shape[1], n).sum(axis=1)
                if not np.isfinite(m).all():
                    raise SystemExit(f"{name} {p} {s}：分數不是有限值")
                arrays[name][f"{p}_{s}"] = m.astype(np.float32)
                arrays[name][f"hash_{p}_{s}"] = np.asarray(st["hash"][(p, s)])
            info["pools"][p]["score seconds"][name] = round(time.time() - t1, 1)
            say(f"{p} {name}：{len(splits)} 組題 {time.time() - t1:.0f} 秒")
            arrays[name][f"cands_{p}"] = np.asarray([official_id(c) for c in cands])
            arrays[name][f"pool_hash_{p}"] = np.asarray(st["pool hash"][p])
    finish(out, arrays, "pref.npz", info, models)
    return 0


def cmd_test(a) -> int:
    from A0276_style_tilt_test import read_rows

    from aicup_go.bench.layout import candidates_file, player_test_file
    from aicup_go.common.repro import git_state
    from aicup_go.submit.formats import read_candidates, read_questions

    numerics()
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pools = tuple(x for x in ("pub", "priv") if x in a.pools.split(","))
    if not pools or set(a.pools.split(",")) - {"pub", "priv"}:
        raise SystemExit(f"--pools {a.pools}")
    out = ROOT / a.out if not Path(a.out).is_absolute() else Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    models = load_models(a.model, device)
    canon = Path(a.run) / "canon/player"
    info: dict = {"script": "A0286_shared_pref_mlp.py test", "run": a.run, "sub": a.sub, "norm": a.norm, "pools computed": list(pools),
                  "cache": a.cache_dir or None, "git": git_state(), "pools": {}}
    arrays: dict = {n: {} for n in models}
    for p in pools:
        qs = read_questions(canon / player_test_file(p))
        cs = read_candidates(canon / candidates_file(p))
        cands = sorted({g.player_id for g in cs})
        if a.sub:
            qs, cands = qs[:a.sub], cands[:a.sub]
            cs = [g for g in cs if g.player_id in set(cands)]
        by = {c: sorted((g for g in cs if g.player_id == c), key=lambda g: g.game_id) for c in cands}
        crow = [(g.sgf, g.color) for c in cands for g in by[c]]
        owner = np.repeat(np.arange(len(cands)), [len(by[c]) for c in cands])
        qrow = [(sg, col) for q in qs for sg, col in zip(q.sgfs, q.colors, strict=True)]
        qof = np.repeat(np.arange(len(qs)), [len(q.sgfs) for q in qs])
        # 和 style_tilt_test 同設定（自己的手、最後一層、不加段位）的快取通用
        cm = {"script": "A0276", "run": a.run, "pool": p, "sub": a.sub, "K": tp.K, "side": "own", "layer": "trunkfinal",
              "ranks": False}
        cdir = Path(a.cache_dir) if a.cache_dir else None
        cg, cnone, csec = read_rows(crow, a.processes, False, "own", "trunkfinal", cdir / f"{p}-cand.npz" if cdir else None,
                                    {**cm, "part": "candidates", "games": len(crow)})
        qg, qnone, qsec = read_rows(qrow, a.processes, False, "own", "trunkfinal", cdir / f"{p}-q.npz" if cdir else None,
                                    {**cm, "part": "questions", "games": len(qrow)})
        cparts = [(x["sx"], x["sl"], x["so"], x["sa"].astype(np.int64), x["ply"]) for x in cg]
        qparts = [(x["sx"], x["sl"], x["so"], x["sa"].astype(np.int64), x["ply"]) for x in qg]
        summ = stack_summaries([game_summary(*q) for q in cparts])
        info["pools"][p] = {"questions": len(qs), "candidates": len(cands), "candidate games": len(cparts),
                            "question games": len(qparts), "candidate games without own move": int(cnone),
                            "question games without own move": int(qnone), "read seconds": round(csec + qsec, 1),
                            "score seconds": {}}
        say(f"{p}：題目 {len(qs)}（{len(qparts)} 盤）、候選 {len(cands)}（{len(cparts)} 盤）；讀 {csec + qsec:.0f} 秒")
        refs = [np.flatnonzero(owner == j) for j in range(len(cands))]
        for name, M in models.items():
            mu_t, sd_t, sd = model_stats(M, a, summ, device)
            t1 = time.time()
            V, E = cand_inputs(summ, refs, sd)
            ll = score_games(M["model"], lambda i, qparts=qparts: qparts[i], len(qparts), V, E, mu_t, sd_t, device)
            s = np.zeros((len(qs), len(cands)))
            np.add.at(s, qof, ll)
            if not np.isfinite(s).all():
                raise SystemExit(f"{name} {p}：分數不是有限值")
            arrays[name][f"{p}__scores"] = s
            arrays[name][f"{p}__cands"] = np.asarray(cands)
            arrays[name][f"{p}__qids"] = np.asarray([q.question_id for q in qs])
            info["pools"][p]["score seconds"][name] = round(time.time() - t1, 1)
            say(f"{p} {name}：計分 {time.time() - t1:.0f} 秒")
    finish(out, arrays, "pref_test.npz", info, models)
    return 0


def main(argv=None) -> int:
    from aicup_go.common.repro import require_hash_seed

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read", help="讀訓練棋手的盤（分塊、可續跑）")
    r.add_argument("--out", required=True)
    r.add_argument("--players", type=int, default=1000)
    r.add_argument("--val", type=int, default=100)
    r.add_argument("--games", type=int, default=12)
    r.add_argument("--chunk-players", type=int, default=50, help="一塊幾人（之後加人時已讀的塊不變）")
    r.add_argument("--processes", type=int, default=8)
    r.add_argument("--role", default="final")
    r.add_argument("--config", default="configs/bench/v1.toml")
    r.add_argument("--data", default="data/raw/v1.0/training", help="v1.0（落子和 v1.1 相同；K-head 名單建在它上面）")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--min-free-gb", type=float, default=30.0)
    r.add_argument("--dry-run", action="store_true", help="只估盤數、磁碟量、時間")
    t = sub.add_parser("train", help="練共用模型")
    t.add_argument("--data", required=True, help="read 的輸出資料夾")
    t.add_argument("--out", required=True)
    t.add_argument("--players", type=int, default=1000)
    t.add_argument("--val", type=int, default=100)
    t.add_argument("--arm", choices=("mlp", "bilinear"), default="mlp")
    t.add_argument("--rank", type=int, default=0, help="r（0：mlp 64、bilinear 80，兩臂參數量相近）")
    t.add_argument("--hidden", type=int, default=64)
    t.add_argument("--steps", type=int, default=4000)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--wd", type=float, default=1e-4)
    t.add_argument("--clip", type=float, default=5.0)
    t.add_argument("--gen", type=float, default=1.0, help="γ：真主人模型下每手平均負對數概似的份量")
    t.add_argument("--same-level", type=float, default=0.75, help="同段位批次的比例")
    t.add_argument("--ref-min", type=int, default=5)
    t.add_argument("--ref-max", type=int, default=10)
    t.add_argument("--max-moves", type=int, default=0, help="目標盤最多用幾手（0＝全部）")
    t.add_argument("--shuffle-owners", action="store_true", help="對照：參考盤換成批外陌生人的")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--log-every", type=int, default=100)
    t.add_argument("--val-every", type=int, default=1000)
    t.add_argument("--no-tilt", action="store_true", help="最後的 val 不擬合折衷版來比")
    for name, hlp in (("official", "官方候選留一盤（style_tilt_official 的格式）"), ("test", "真題（style_tilt_test 的格式）")):
        o = sub.add_parser(name, help=hlp)
        o.add_argument("--model", action="append", required=True, help="名字=model.pt，可以給好幾個（共用一次讀棋）")
        o.add_argument("--out", required=True)
        o.add_argument("--processes", type=int, default=8)
        o.add_argument("--pools", default="pub,priv")
        o.add_argument("--norm", choices=("train", "pool"), default="train")
        o.add_argument("--cache-dir", default="", help="讀棋快取（有就讀、沒有就讀完存起來）")
        o.add_argument("--sub", type=int, default=0, help="煙霧測試：每池只用前 N 位候選")
        if name == "official":
            o.add_argument("--test-dir", default="data/raw/test/20261108/player")
        else:
            o.add_argument("--run", default="runs/20261119-162637_player-v2")
    a = ap.parse_args(argv)
    require_hash_seed()
    return {"read": cmd_read, "train": cmd_train, "official": cmd_official, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
