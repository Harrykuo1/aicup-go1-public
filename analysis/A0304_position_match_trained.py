"""參考局面比對・訓練版：從訓練棋手學「哪些參考局面可信、偏離要怎麼比」，只在每題的前 10 名內重排。

建在不訓練版（``position_match``）的偏離與局面描述上，加上學出來的相似度、每盤票數上限、可信度、題目側的組內中心化、
熟悉度與手數分段份量（見 ``PosMatch``）；損失＝組內交叉熵。子指令：``train``（訓練棋手的假題：一人 k 盤當題、10 − k 盤
當參考，同組 9 位一半難負例 → ``model.pt``）、``official``（官方候選留一盤，只對前 10 名打分 → ``pmt.npz``、
``pmt_rnd.npz``）、``merge``（合併各池分開算的資料夾）、``synth-train``（測試用的合成資料）。正式題的分數由
``player_bundle test-pm`` 用同一個模型算。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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

import A0286_shared_pref_mlp as a86
import A0303_position_match as a03
from A0259_official_check import POOLS, official_id, read_test_games, setup_pools, split_names

D = 384
TOP16 = 16
LAM = 0.3  # 白化的 λ（同 position_match）
CUTS = (60, 160)  # 手數三段（同 shared_pref_mlp）
KGAMES = (1, 2, 3, 5)
GROUP = 10  # 一組候選幾人（1 正 9 負；官方前 10 名）
SEED = 20261122  # 隨機局面對照的種子（同 position_match）
TEST_DIR = "data/raw/test/20261108/player"
VAL_KS = (4, 32)  # 驗證時一起算的不訓練 pm_k（各池選定的 K）


def say(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def resolve(path: str) -> Path:
    return Path(path) if Path(path).is_absolute() else ROOT / path


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    return a03.sha256_file(path)


def numerics(threads: int) -> None:
    """CPU 執行緒固定（torch 與 numpy 的 BLAS 都是 --threads）、確定性演算法：同一台、同樣執行緒數重跑逐位相同。
    （numpy 的 BLAS 執行緒數會改變白化統計的最後幾位：煙霧測試實測，沒固定時差在第 7 位有效數字。）"""
    from threadpoolctl import threadpool_limits

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    threadpool_limits(limits=max(1, threads))
    torch.set_num_threads(max(1, threads))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def phase_of(ply: np.ndarray) -> np.ndarray:
    return np.digitize(np.asarray(ply), CUTS).astype(np.int8)


# ---- 模型 ---------------------------------------------------------------------------------------------

class PosMatch(nn.Module):
    """題目幾手 × 一組候選的參考手 → 每手每位候選的分數 (C, Q)。
    - 相似度 sim(t, r)＝desc_t·(I + Ua·Vaᵀ)·desc_r（Ua＝0 時是餘弦）；注意力 α＝softmax_r(s·sim)，在候選的參考手上
      正規化；每盤參考的 α 總和超過 κ（cap）就等比例壓到 κ。
    - m_loc＝Σ α′·d_r；m_glob＝候選全部參考手的平均偏離；λ＝σ(a·max_r sim + b)；m＝λ·m_loc + (1 − λ)·m_glob。
    - 一致程度＝(d_t − β·c̄_t)·(I + Ub·Vbᵀ)·m，c̄_t＝同一題這組候選的 m 平均（只減題目那一側，不影響排序）。
    - 熟悉度＝log 平均 exp(s·sim)，份量 φ；手數三段（< 60、60～159、≥ 160）各一個份量 softplus(w)。
    每手分數＝份量 ×（實下點那格有效時的一致程度 + φ·熟悉度）；``total``：整題相加 ÷ √題目手數 × 尺度。"""

    def __init__(self, rank: int = 32, s0: float = 20.0, cap: float = 0.5, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.rank, self.s0, self.cap, self.seed = rank, s0, cap, seed
        self.Ua = nn.Parameter(torch.zeros(D, rank))
        self.Va = nn.Parameter(torch.randn(D, rank, generator=g) / math.sqrt(D))
        self.Ub = nn.Parameter(torch.zeros(D, rank))
        self.Vb = nn.Parameter(torch.randn(D, rank, generator=g) / math.sqrt(D))
        self.log_s = nn.Parameter(torch.tensor(math.log(s0)))
        self.gate_a = nn.Parameter(torch.tensor(0.0))
        self.gate_b = nn.Parameter(torch.tensor(3.0))
        self.beta = nn.Parameter(torch.tensor(0.0))
        self.phi = nn.Parameter(torch.tensor(0.0))
        self.w_phase = nn.Parameter(torch.full((3,), math.log(math.e - 1.0)))
        self.log_scale = nn.Parameter(torch.tensor(0.0))

    def config(self) -> dict:
        return {"rank": self.rank, "s0": self.s0, "cap": self.cap, "seed": self.seed}

    @torch.no_grad()
    def scalars(self) -> dict:
        return {"temperature s": self.log_s.exp().item(), "gate a": self.gate_a.item(), "gate b": self.gate_b.item(),
                "beta (group centring)": self.beta.item(), "phi (familiarity)": self.phi.item(),
                "phase weights": [round(x, 4) for x in F.softplus(self.w_phase).tolist()],
                "scale": self.log_scale.exp().item(),
                "|Ua Va^T| (fro)": (self.Ua @ self.Va.T).norm().item(), "|Ub Vb^T| (fro)": (self.Ub @ self.Vb.T).norm().item()}

    def per_move(self, b: dict, permuted: bool = False) -> torch.Tensor:
        """b＝`pack` 的輸出。permuted：相似度改用打亂後的局面描述（隨機局面對照）。回傳 (C, Q)。"""
        qd, qv = b["qd"], b["qv"]
        keys = b["rd_perm"] if permuted else b["rd"]
        mask = b["rmask"]
        qa = qd + (qd @ self.Ua) @ self.Va.T
        sim = torch.einsum("qd,crd->cqr", qa, keys)
        s = self.log_s.exp()
        logit = (s * sim).masked_fill(~mask[:, None, :], float("-inf"))
        alpha = torch.softmax(logit, dim=2)
        nref = mask.sum(dim=1).clamp_min(1).to(sim.dtype)
        fam = torch.logsumexp(logit, dim=2) - nref.log()[:, None]
        maxsim = sim.masked_fill(~mask[:, None, :], float("-inf")).max(dim=2).values
        oh = b["onehot"]
        gsum = torch.bmm(alpha, oh)
        cap = torch.full_like(gsum, self.cap)
        alpha = alpha * torch.bmm(cap / torch.maximum(gsum, cap), oh.transpose(1, 2))
        rv = b["rv"]
        mloc = torch.bmm(alpha, rv)
        mglob = rv.sum(dim=1) / nref[:, None]
        lam = torch.sigmoid(self.gate_a * maxsim + self.gate_b)[..., None]
        m = lam * mloc + (1.0 - lam) * mglob[:, None, :]
        z = qv - self.beta * m.mean(dim=0)
        zm = z + (z @ self.Ub) @ self.Vb.T
        agree = (zm[None] * m).sum(dim=2)
        w = F.softplus(self.w_phase)[b["qph"]]
        return w[None, :] * (b["qok"][None, :] * agree + self.phi * fam)

    def total(self, per: torch.Tensor) -> torch.Tensor:
        return self.log_scale.exp() * per.sum(dim=1) / math.sqrt(max(per.shape[1], 1))


def weights_sha(m: nn.Module) -> str:
    return a86.weights_sha(m)


def pack(desc: np.ndarray, dev: np.ndarray, valid: np.ndarray, phase: np.ndarray, qmoves: np.ndarray,
         refs: list[np.ndarray], rgames: list[np.ndarray], perms: list[np.ndarray] | None = None, device="cpu") -> dict:
    """題目手 qmoves、每位候選的參考手 refs[c]（每盤一個編號 rgames[c]）→ 補齊的張量。沒有參考手的候選補一手全 0
    （分數 0）。perms[c]：隨機局面對照，參考手的局面描述照這個順序打亂（偏離、盤不動）。"""
    C = len(refs)
    R = max(1, max(len(r) for r in refs))
    idx = np.zeros((C, R), np.int64)
    pidx = np.zeros((C, R), np.int64)
    mask = np.zeros((C, R), bool)
    gl = np.zeros((C, R), np.int64)
    zero = np.zeros(C, bool)
    G = 1
    for c, (r, g) in enumerate(zip(refs, rgames, strict=True)):
        n = len(r)
        if n == 0:
            mask[c, 0] = True
            zero[c] = True
            continue
        idx[c, :n] = r
        pidx[c, :n] = r[perms[c]] if perms is not None else r
        mask[c, :n] = True
        _, loc = np.unique(g, return_inverse=True)
        gl[c, :n] = loc
        G = max(G, int(loc.max()) + 1)
    pad = ~mask | zero[:, None]  # 補齊的位置（與沒有參考手的候選）一律 0：「整體平均」那一項會加總全部的列
    rd = desc[idx]
    rv = dev[idx]
    rd[pad] = 0.0
    rv[pad] = 0.0
    oh = np.zeros((C, R, G), np.float32)
    np.put_along_axis(oh, gl[..., None], 1.0, axis=2)
    oh *= mask[..., None]
    out = {"qd": desc[qmoves], "qv": dev[qmoves], "qok": valid[qmoves].astype(np.float32),
           "qph": phase[qmoves].astype(np.int64), "rd": rd, "rv": rv, "rmask": mask, "onehot": oh}
    if perms is not None:
        rdp = desc[pidx]
        rdp[pad] = 0.0
        out["rd_perm"] = rdp
    return {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in out.items()}


# ---- 訓練資料：每手的局面描述與偏離 ---------------------------------------------------------------------

class Moves:
    """``shared_pref_mlp.Store`` 全部棋手每一手的局面描述（長度 1）與偏離（白化），照 ``position_match`` 的算法；統計用全部的手。"""

    def __init__(self, st: a86.Store) -> None:
        t0 = time.time()
        self.glen = st.glen.astype(np.int64)
        self.goff = np.concatenate([[0], np.cumsum(self.glen)]).astype(np.int64)
        n = int(self.goff[-1])
        mu, sd = a86.norm_stats(st.summ, np.arange(len(self.glen)))
        self.desc = np.empty((n, D), np.float32)
        self.dev = np.empty((n, D), np.float32)
        self.valid = np.zeros(n, bool)
        self.phase = np.zeros(n, np.int8)
        fisher = np.zeros((D, D))
        lo = 0
        for src in st.src:
            m = len(src["sa"])
            d_, v_, f_, ok = a03.move_arrays(src["sx"], src["sl"], src["so"], src["sa"], mu, sd)
            self.desc[lo:lo + m], self.dev[lo:lo + m], self.valid[lo:lo + m] = d_, v_, ok
            self.phase[lo:lo + m] = phase_of(src["ply"])
            fisher += f_
            lo += m
        if lo != n:
            raise SystemExit(f"手數不一致：{lo} ≠ {n}")
        self.finfo = a03.finish_arrays(self.desc, self.dev, fisher, self.valid, LAM, "mahal")
        self.mu, self.sd = mu, sd
        self.seconds = round(time.time() - t0, 1)

    def moves_of(self, games) -> np.ndarray:
        games = np.asarray(games, np.int64)
        if len(games) == 0:
            return np.zeros(0, np.int64)
        return np.concatenate([np.arange(self.goff[g], self.goff[g + 1]) for g in games])

    def player_mean(self, games_of: list[np.ndarray]) -> np.ndarray:
        """每位棋手全部棋的平均偏離（白化後；只算實下點那格有效的手）＝「整體平均」代理分數用。"""
        out = np.zeros((len(games_of), D))
        for p, g in enumerate(games_of):
            mv = self.moves_of(g)
            mv = mv[self.valid[mv]]
            if len(mv):
                out[p] = self.dev[mv].astype(np.float64).mean(axis=0)
        return out


def sgf_ids(root: Path, players: int, val: int, games: int) -> np.ndarray:
    """Store 的每一盤（同 Store 的順序）一個 SGF 內容的雜湊編號：同一份棋譜（兩位棋手各一方）拿到同一個編號。"""
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    hs = []
    for role, n in (("t", players), ("v", val)):
        for pl in plan[role][:n]:
            if len(pl["games"]) != games:
                raise SystemExit(f"plan.json：{pl['player']} 有 {len(pl['games'])} 盤（要 {games}）")
            hs += [hashlib.sha256(g[0].encode()).hexdigest() for g in pl["games"]]
    _, ids = np.unique(np.asarray(hs), return_inverse=True)
    return ids.astype(np.int64)


# ---- 假題 ----------------------------------------------------------------------------------------------

def make_episode(rng: np.random.Generator, anchor: int, pool: np.ndarray, games_of: list[np.ndarray],
                 glen: np.ndarray, sgf: np.ndarray, vbar: np.ndarray, qsum_of, k: int,
                 group: int = GROUP, hard: int = 5, hard_pool: int = 15) -> dict | None:
    """anchor 的 k 盤（有自己的手的盤）當題、另外 10 − k 盤當他的參考；同組另外 group − 1 位（pool 裡、不含 anchor）：
    hard 位從「整體平均」代理分數前 hard_pool 名抽，其餘隨機；每人隨機 10 − k 盤當參考。和題目同一份 SGF 的盤不進
    任何人的參考。候選順序打亂；label＝正解的位置。"""
    g = games_of[anchor]
    ne = g[glen[g] > 0]
    if len(ne) < k:
        return None
    q = np.sort(rng.choice(ne, k, replace=False))
    qs = set(sgf[q].tolist())
    rest = g[~np.isin(g, q)]
    others = pool[pool != anchor]
    n_neg = min(group - 1, len(others))
    proxy = vbar[others] @ qsum_of(q)
    order = others[np.lexsort((others, -proxy))]
    top = order[:min(hard_pool, len(order))]
    h = rng.choice(top, min(hard, n_neg, len(top)), replace=False)
    left = others[~np.isin(others, h)]
    r = rng.choice(left, n_neg - len(h), replace=False)
    cands = np.concatenate([[anchor], h, r]).astype(np.int64)
    refs, dropped = [], 0
    for j in cands:
        pool_g = rest if j == anchor else games_of[j]
        ok = pool_g[~np.isin(sgf[pool_g], list(qs))]
        dropped += len(pool_g) - len(ok)
        refs.append(np.sort(rng.choice(ok, min(10 - k, len(ok)), replace=False)))
    perm = rng.permutation(len(cands))
    return {"q": q, "cands": cands[perm], "refs": [refs[i] for i in perm], "label": int(np.flatnonzero(perm == 0)[0]),
            "k": k, "hard": h, "same sgf dropped": dropped}


def episode_tensors(mv: Moves, ep: dict, rng: np.random.Generator | None, max_query: int, device) -> dict:
    qm = mv.moves_of(ep["q"])
    if rng is not None and max_query and len(qm) > max_query:
        qm = np.sort(rng.choice(qm, max_query, replace=False))
    refs = [mv.moves_of(r) for r in ep["refs"]]
    rg = [np.repeat(r, mv.glen[r]) for r in ep["refs"]]
    return pack(mv.desc, mv.dev, mv.valid, mv.phase, qm, refs, rg, device=device)


def untrained_scores(mv: Moves, ep: dict, ks=VAL_KS) -> dict:
    """不訓練版的臂（``position_match.move_scores``，同一份特徵）：每位候選的整題分數。"""
    qm = mv.moves_of(ep["q"])
    out: dict = {}
    for c, r in enumerate(ep["refs"]):
        rm = mv.moves_of(r)
        sc, _ = a03.move_scores(mv.dev[qm], mv.desc[qm], mv.dev[rm], mv.desc[rm], np.repeat(r, mv.glen[r]), ks,
                                np.random.default_rng([SEED, 7, c]))
        for arm in [f"pm_k{k}" for k in ks] + ["glob"]:
            out.setdefault(arm, np.zeros(len(ep["refs"])))[c] = float(sc[arm].sum())
    return out


def hit_share(scores: np.ndarray, label: int) -> float:
    """第一名命中（同分時平分）。"""
    top = scores.max()
    tie = np.flatnonzero(scores >= top)
    return float(label in tie) / len(tie)


def val_episodes(mv: Moves, val_players: np.ndarray, games_of, sgf, vbar, qsum_of, seed: int, draws: int,
                 hard: int, hard_pool: int) -> list[dict]:
    from aicup_go.common.repro import derive_seed

    eps = []
    for i in val_players:
        for k in KGAMES:
            for d in range(draws):
                rng = np.random.default_rng(derive_seed(seed, "a0304-val", int(i), k, d))
                ep = make_episode(rng, int(i), val_players, games_of, mv.glen, sgf, vbar, qsum_of, k,
                                  hard=hard, hard_pool=hard_pool)
                if ep is not None:
                    eps.append(ep)
    return eps


@torch.no_grad()
def evaluate(model: PosMatch, mv: Moves, eps: list[dict], device) -> dict:
    model.eval()
    hits: dict = {}
    for ep in eps:
        S = model.total(model.per_move(episode_tensors(mv, ep, None, 0, device))).double().cpu().numpy()
        hits.setdefault(ep["k"], []).append(hit_share(S, ep["label"]))
    model.train()
    return summarise(hits)


def summarise(hits: dict) -> dict:
    allh = [h for v in hits.values() for h in v]
    out = {"top1": round(float(np.mean(allh)), 5), "episodes": len(allh)}
    for k in sorted(hits):
        out[f"top1 k{k}"] = round(float(np.mean(hits[k])), 5)
    return out


def calibrate_scale(model: PosMatch, mv: Moves, eps: list[dict], device) -> float:
    """起點的尺度：前幾組假題的組內分數標準差平均 → 尺度設成它的倒數（之後學）。"""
    sds = []
    with torch.no_grad():
        for ep in eps:
            S = model.total(model.per_move(episode_tensors(mv, ep, None, 0, device))).double().cpu().numpy()
            sds.append(S.std())
    sd = float(np.mean(sds)) if sds else 1.0
    return 1.0 / sd if sd > 0 else 1.0


def cmd_train(a) -> int:
    from aicup_go.common.repro import derive_seed, env_snapshot, git_state, require_hash_seed

    require_hash_seed()
    numerics(a.threads)
    device = torch.device(a.device)
    out = resolve(a.out)
    out.mkdir(parents=True, exist_ok=False)
    root = resolve(a.data)
    st = a86.Store(root, a.players, a.val)
    say(f"資料：訓練 {st.n_train} 人、val {st.n_val} 人、{len(st.glen)} 盤、{int(st.glen.sum())} 手")
    mv = Moves(st)
    say(f"每手的描述與偏離好了（{mv.seconds:.0f} 秒）；{mv.finfo}")
    sgf = sgf_ids(root, a.players, a.val, int(st.meta["games"]))
    games_of = st.player_games
    vbar = mv.player_mean(games_of)

    def qsum_of(q):
        m = mv.moves_of(q)
        return mv.dev[m].astype(np.float64).sum(axis=0)

    tr = np.arange(st.n_train)
    va = np.arange(st.n_train, st.n_train + st.n_val)
    veps = val_episodes(mv, va, games_of, sgf, vbar, qsum_of, a.seed, a.val_draws, a.hard, a.hard_pool) if len(va) else []
    t0 = time.time()
    base: dict = {}
    for ep in veps:
        sc = untrained_scores(mv, ep)
        for arm, S in sc.items():
            base.setdefault(arm, {}).setdefault(ep["k"], []).append(hit_share(S, ep["label"]))
    base_sum = {arm: summarise(h) for arm, h in base.items()}
    if veps:
        base_sum["random"] = {"top1": round(float(np.mean([1 / len(ep["refs"]) for ep in veps])), 5)}
    say(f"val {len(veps)} 組假題；不訓練的對照（{time.time() - t0:.0f} 秒）：" + json.dumps(base_sum, ensure_ascii=False))
    torch.manual_seed(derive_seed(a.seed, "a0304-init"))
    model = PosMatch(a.rank, a.s0, a.cap, derive_seed(a.seed, "a0304-lora")).to(device)
    rng = np.random.default_rng(derive_seed(a.seed, "a0304-episodes"))

    def draw(n: int) -> list[dict]:
        eps: list[dict] = []
        while len(eps) < n:
            ep = make_episode(rng, int(rng.choice(tr)), tr, games_of, mv.glen, sgf, vbar, qsum_of,
                              int(rng.choice(KGAMES)), hard=a.hard, hard_pool=a.hard_pool)
            if ep is not None:
                eps.append(ep)
        return eps

    cal = draw(a.calib)
    with torch.no_grad():
        model.log_scale.fill_(math.log(calibrate_scale(model, mv, cal, device)))
    say(f"起點尺度 {model.log_scale.exp().item():.4g}（{a.calib} 組假題校準）")
    lora = [model.Ua, model.Va, model.Ub, model.Vb]
    rest = [p for n_, p in model.named_parameters() if n_ not in ("Ua", "Va", "Ub", "Vb")]
    opt = torch.optim.AdamW([{"params": lora, "weight_decay": a.wd}, {"params": rest, "weight_decay": 0.0}], lr=a.lr)
    warm = max(1, min(100, a.steps // 10))

    def lr_at(s: int) -> float:
        return min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    info: dict = {"args": vars(a), "data id": st.data_id(), "data meta": st.meta, "params": a86.n_params(model),
                  "config": model.config(), "train players": int(st.n_train), "val players": int(st.n_val),
                  "features": {**mv.finfo, "seconds": mv.seconds}, "val episodes": len(veps),
                  "val untrained (same episodes)": base_sum, "git": git_state(), "env": env_snapshot(),
                  "threads": torch.get_num_threads(), "device": str(device), "log": [], "val": {}}
    if veps:
        v = evaluate(model, mv, veps, device)
        info["val"]["0"] = v
        say(f"val 第 0 步（起點≈不訓練版的軟版本）：{v}")
    acc = {"loss": 0.0, "top1": 0.0, "n": 0, "dropped": 0}
    t0 = time.time()
    for step in range(1, a.steps + 1):
        eps = draw(a.batch)
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for ep in eps:
            S = model.total(model.per_move(episode_tensors(mv, ep, rng, a.max_query, device)))
            loss = F.cross_entropy(S[None], torch.tensor([ep["label"]], device=device))
            (loss / len(eps)).backward()
            tot += loss.item()
            acc["top1"] += hit_share(S.detach().double().cpu().numpy(), ep["label"])
            acc["dropped"] += ep["same sgf dropped"]
        torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
        sched.step()
        if not math.isfinite(tot):
            raise SystemExit(f"第 {step} 步損失不是有限值")
        acc["loss"] += tot / len(eps)
        acc["n"] += 1
        if step % a.log_every == 0 or step == a.steps:
            row = {"step": step, "loss": round(acc["loss"] / acc["n"], 5),
                   "train top1": round(acc["top1"] / (acc["n"] * a.batch), 4),
                   "same sgf refs dropped": acc["dropped"], "lr": round(sched.get_last_lr()[0], 7),
                   "seconds": round(time.time() - t0, 1), **{k: round(v, 4) if isinstance(v, float) else v
                                                              for k, v in model.scalars().items()}}
            info["log"].append(row)
            say(f"第 {step} 步：損失 {row['loss']:.4f}、組內第一名 {row['train top1']:.3f}、{row['seconds']:.0f} 秒；"
                f"s {row['temperature s']:.2f}、β {row['beta (group centring)']:.3f}、φ {row['phi (familiarity)']:.3f}")
            acc = {"loss": 0.0, "top1": 0.0, "n": 0, "dropped": 0}
        if veps and (step % a.val_every == 0 or step == a.steps):
            v = evaluate(model, mv, veps, device)
            info["val"][str(step)] = v
            say(f"val 第 {step} 步：{v}")
        if a.yield_file and Path(a.yield_file).exists():
            say(f"{a.yield_file} 存在：停（exit 3；重跑從第 0 步開始）")
            return 3
    info["train seconds"] = round(time.time() - t0, 1)
    info["final scalars"] = model.scalars()
    info["weights sha256"] = weights_sha(model)
    ck = {"state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "config": model.config(),
          "meta": {"script": "A0304 train", "data id": st.data_id(), "weights sha256": info["weights sha256"],
                   "steps": a.steps, "seed": a.seed, "final step": a.steps}}
    torch.save(ck, out / "model.pt")
    info["model.pt sha256"] = sha256_file(out / "model.pt")
    write_json(out / "train.json", info)
    (out / "SHA256SUMS").write_text(f"{info['model.pt sha256']}  model.pt\n", encoding="utf-8")
    say(f"寫好 {out}/model.pt（最後一步＝第 {a.steps} 步；權重 {info['weights sha256'][:12]}…）")
    return 0


def load_model(path: str, device) -> tuple[PosMatch, dict]:
    ck = torch.load(resolve(path), map_location=device, weights_only=True)
    m = PosMatch(**ck["config"]).to(device)
    m.load_state_dict(ck["state"])
    m.eval()
    return m, {"path": path, "sha256": sha256_file(resolve(path)), "weights sha256": weights_sha(m),
               "config": ck["config"], "meta": ck.get("meta"), "scalars": m.scalars()}


# ---- official -----------------------------------------------------------------------------------------

def load_cache_ply(cache_dir: str, pool: str, meta: dict):
    """``position_match.load_cache`` 再加每手的手數（tilt 讀棋快取有存 ply）。"""
    arr, off, csha = a03.load_cache(cache_dir, pool, meta)
    with np.load(resolve(cache_dir) / f"{pool}.npz", allow_pickle=False) as z:
        ply = np.asarray(z["ply"])
    if len(ply) != off[-1]:
        raise SystemExit(f"快取 {pool}：ply 的長度 {len(ply)} ≠ {off[-1]}")
    return arr, off, csha, ply


@torch.no_grad()
def split_official(model: PosMatch, desc, dev, valid, phase, qm, rm, rg, top: np.ndarray, seed: list[int], device):
    """一組題：每列 i 對 top[i] 那幾位候選的主臂與隨機局面對照分數 (n, T)。"""
    n, T = top.shape
    if np.intersect1d(np.concatenate(qm), np.concatenate(rm)).size:  # 防呆：題目的手不能出現在任何人的參考裡
        raise SystemExit("題目的手出現在參考裡（切法錯了）")
    perms = [np.random.default_rng([*seed, j]).permutation(len(rm[j])) for j in range(n)]
    S = {"pmt": np.zeros((n, T)), "pmt_rnd": np.zeros((n, T))}
    for i in range(n):
        js = [int(j) for j in top[i]]
        b = pack(desc, dev, valid, phase, qm[i], [rm[j] for j in js], [rg[j] for j in js], [perms[j] for j in js],
                 device=device)
        S["pmt"][i] = model.total(model.per_move(b)).double().cpu().numpy()
        S["pmt_rnd"][i] = model.total(model.per_move(b, permuted=True)).double().cpu().numpy()
    return S


def cmd_official(a) -> int:
    import A0271_style_tilt_official as t71

    from aicup_go.common.repro import git_state, require_hash_seed

    require_hash_seed()
    numerics(a.threads)
    device = torch.device(a.device)
    pools = tuple(x for x in POOLS if x in a.pools.split(","))
    if not pools or set(a.pools.split(",")) - set(POOLS):
        raise SystemExit(f"--pools {a.pools}")
    if a.top == "rand" and not a.sub:
        raise SystemExit("--top rand 只給 --sub 的煙霧測試")
    out = resolve(a.out)
    out.mkdir(parents=True, exist_ok=False)
    model, minfo = load_model(a.model, device)
    full = read_test_games(resolve(a.test_dir))
    splits = split_names(list(range(10)), list(KGAMES), 3)
    if a.sub:
        keep = {p: set(sorted({g.player_id for g in full[p]})[:a.sub]) for p in POOLS}
        full = {p: [g for g in full[p] if g.player_id in keep[p]] for p in POOLS}
    st = setup_pools({p: full[p] for p in POOLS}, splits)
    tops, tinfo = a03.load_tops(a.top, a.top_n, pools, splits, st)
    arms = ("pmt", "pmt_rnd")
    files: dict = {arm: {} for arm in arms}
    info: dict = {"script": "A0304_position_match_trained.py official", "model": minfo, "top n": a.top_n, "lambda": LAM, "seed": SEED,
                  "cache": a.cache_dir, "sub": a.sub, "threads": torch.get_num_threads(), "device": str(device),
                  **tinfo, "git": git_state(), "pools": {}}
    for p in pools:
        t_pool = time.time()
        cands, _ = st["order"][p]
        n = len(cands)
        cmeta = {"script": "A0271", "test dir": a.test_dir, "pool": p, "sub": a.sub, "K": TOP16, "side": "own",
                 "layer": "trunkfinal", "ranks": False, "games": n * 10}
        arr, off, csha, ply = load_cache_ply(a.cache_dir, p, cmeta)
        say(f"{p}：讀快取 {len(arr['lens'])} 盤、{off[-1]} 手（{time.time() - t_pool:.0f} 秒）")
        views = [{"sx": arr["sx"][off[g]:off[g + 1]], "so": arr["so"][off[g]:off[g + 1]]} for g in range(n * 10)]
        mu, sd, _ = t71.pool_stats(views, "raw384")  # 該池自己的統計（同 position_match、tilt）
        del views
        desc, dev, fisher, valid = a03.move_arrays(arr["sx"], arr["sl"], arr["so"], arr["sa"], mu, sd)
        del arr
        finfo = a03.finish_arrays(desc, dev, fisher, valid, LAM, "mahal")
        phase = phase_of(ply)
        say(f"{p}：每手的描述與偏離好了（{time.time() - t_pool:.0f} 秒）；{finfo}")
        secs = {}
        for si, s in enumerate(splits):
            t1 = time.time()
            qm, rm, rg = a03.split_layout(n, np.asarray(st["q"][(p, s)]), off)
            S = split_official(model, desc, dev, valid, phase, qm, rm, rg, tops[(p, s)], [SEED, POOLS.index(p), si],
                               device)
            for arm in arms:
                if not np.isfinite(S[arm]).all():
                    raise SystemExit(f"{arm} {p} {s}：分數不是有限值")
                files[arm][f"{p}_{s}"] = a03.restricted(S[arm], tops[(p, s)])
                files[arm][f"hash_{p}_{s}"] = np.asarray(st["hash"][(p, s)])
            secs[s] = round(time.time() - t1, 1)
            say(f"{p} {s}：{secs[s]:.0f} 秒")
        for arm in arms:
            files[arm][f"cands_{p}"] = np.asarray([official_id(c) for c in cands])
            files[arm][f"pool_hash_{p}"] = np.asarray(st["pool hash"][p])
        info["pools"][p] = {"candidates": n, "cache sha256": csha, **finfo, "seconds per split": secs,
                            "seconds (pool)": round(time.time() - t_pool, 1)}
        del desc, dev
    sums = []
    for arm in arms:
        np.savez_compressed(out / f"{arm}.npz", **files[arm])
        sums.append(f"{sha256_file(out / f'{arm}.npz')}  {arm}.npz")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    write_json(out / "a0304.json", info)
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
        f = d / "a0304.json"
        infos[str(d)] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    write_json(out / "a0304.json", {"merged from": infos})
    say(f"合併 {len(dirs)} 份 → {out}（{len(names)} 個檔）")
    return 0


# ---- 煙霧測試：合成資料 ------------------------------------------------------------------------------------


def cmd_synth_train(a) -> int:
    """``shared_pref_mlp read`` 格式的合成資料：--types 種局面（局面描述各自聚在一個中心）；--plant > 0：每位棋手在每種局面有自己的
    偏離方向（兩種局面時方向相反，所以整體平均約為 0）；--nuisance > 0：實下點的前 32 維另加和身分無關的雜訊
    （沒訓練的度量一視同仁，訓練版要學會壓低它們）。"""
    root = resolve(a.out)
    (root / "chunks").mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(a.seed)
    n = a.players + a.val
    centres = rng.normal(size=(a.types, D)) * 2.0
    style = rng.normal(size=(n, a.types, D))
    style /= np.linalg.norm(style, axis=2, keepdims=True)
    if a.types == 2:
        style[:, 1] = -style[:, 0]
    plan: dict = {"t": [], "v": []}
    for p in range(n):
        role = "t" if p < a.players else "v"
        plan[role].append({"player": f"syn{p:04d}", "level": "1D", "rows": list(range(p * a.games, (p + 1) * a.games)),
                           "games": [[f"(;SYN[{p}-{g}])", "B"] for g in range(a.games)]})
    write_json(root / "meta.json", {"script": "A0304 synth-train", "games": a.games, "chunk players": a.chunk_players,
                                    "K": TOP16, "seed": a.seed, "plant": a.plant, "types": a.types,
                                    "nuisance": a.nuisance})
    (root / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    for role, base in (("t", 0), ("v", a.players)):
        for lo, hi in a86.chunk_ranges(len(plan[role]), a.chunk_players):
            per = []
            for p in range(base + lo, base + hi):
                for _ in range(a.games):
                    m = a.moves
                    tau = rng.integers(0, a.types, m)
                    X = centres[tau][:, None, :] + rng.normal(size=(m, TOP16 + 1, D))
                    act = rng.integers(0, TOP16, m)
                    X[np.arange(m), act] += a.plant * style[p, tau]
                    X[np.arange(m), act, :32] += a.nuisance * rng.normal(size=(m, 32))
                    X[:, TOP16] = X[np.arange(m), act]
                    so = np.ones((m, TOP16 + 1), bool)
                    so[:, TOP16] = False
                    per.append((X.astype(np.float16), np.full((m, TOP16 + 1), np.log(1 / TOP16), np.float32), so,
                                act.astype(np.int8), (np.arange(m) * 2).astype(np.int16)))
            arrays = {k: np.concatenate([x[i] for x in per]) for i, k in enumerate(("sx", "sl", "so", "sa", "ply"))}
            arrays["glen"] = np.array([len(x[3]) for x in per], np.int32)
            arrays.update(a86.stack_summaries([a86.game_summary(*x) for x in per]))
            d = root / "chunks" / a86.chunk_name(role, lo, hi)
            d.mkdir()
            for k, v in arrays.items():
                np.save(d / f"{k}.npy", v)
            write_json(d / "done.json", {"role": role, "players": [lo, hi],
                                         "rows": [pl["rows"] for pl in plan[role][lo:hi]], "synthetic": True})
    say(f"合成 {n} 人 × {a.games} 盤 × {a.moves} 手 → {root}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="從訓練棋手的假題學（只讀 shared_pref_mlp read 的輸出）")
    t.add_argument("--data", required=True, help="shared_pref_mlp read 的輸出資料夾（runs/a0286-read-p1000）")
    t.add_argument("--out", required=True)
    t.add_argument("--players", type=int, default=1000)
    t.add_argument("--val", type=int, default=100)
    t.add_argument("--steps", type=int, default=2000)
    t.add_argument("--batch", type=int, default=16, help="每步幾組假題")
    t.add_argument("--max-query", type=int, default=128, help="訓練時每組題目最多幾手（驗證、正式用全部）")
    t.add_argument("--hard", type=int, default=5, help="每組幾位難負例（其餘隨機）")
    t.add_argument("--hard-pool", type=int, default=15, help="難負例從代理分數前幾名抽")
    t.add_argument("--rank", type=int, default=32)
    t.add_argument("--s0", type=float, default=20.0)
    t.add_argument("--cap", type=float, default=0.5, help="同一盤參考的總權重上限 κ")
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--wd", type=float, default=1e-3)
    t.add_argument("--clip", type=float, default=5.0)
    t.add_argument("--calib", type=int, default=32, help="起點尺度用幾組假題校準")
    t.add_argument("--val-draws", type=int, default=2, help="val 每人每種盤數幾組假題")
    t.add_argument("--val-every", type=int, default=250)
    t.add_argument("--log-every", type=int, default=50)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--threads", type=int, default=8)
    t.add_argument("--device", default="cpu")
    t.add_argument("--yield-file", default="")
    o = sub.add_parser("official", help="官方候選留一盤，只排每題的前 10 名")
    o.add_argument("--model", required=True)
    o.add_argument("--cache-dir", required=True)
    o.add_argument("--top", required=True, help="top10.npz（position_match top）、同格式的矩陣檔，或 rand（只給 --sub）")
    o.add_argument("--top-n", type=int, default=10)
    o.add_argument("--pools", default="pub,priv")
    o.add_argument("--threads", type=int, default=16)
    o.add_argument("--device", default="cpu")
    o.add_argument("--sub", type=int, default=0, help="煙霧測試：每池只用前 N 位候選（快取也要是同樣 --sub 存的）")
    o.add_argument("--test-dir", default=TEST_DIR)
    o.add_argument("--out", required=True)
    m = sub.add_parser("merge")
    m.add_argument("dirs", nargs="+")
    m.add_argument("--out", required=True)
    y = sub.add_parser("synth-train", help="測試：shared_pref_mlp read 格式的合成資料")
    y.add_argument("--out", required=True)
    y.add_argument("--players", type=int, default=40)
    y.add_argument("--val", type=int, default=12)
    y.add_argument("--games", type=int, default=12)
    y.add_argument("--moves", type=int, default=20)
    y.add_argument("--types", type=int, default=2)
    y.add_argument("--plant", type=float, default=0.0)
    y.add_argument("--nuisance", type=float, default=0.0)
    y.add_argument("--chunk-players", type=int, default=10)
    y.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    return {"train": cmd_train, "official": cmd_official, "merge": cmd_merge,
            "synth-train": cmd_synth_train}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
