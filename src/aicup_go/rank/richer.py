"""Richer per-move KataGo statistics for `rank`, from both players' moves.

Beyond ``rank.movequality``'s 24 phase means (``own0``): policy-rank shares and log p percentiles
(``own1``), entropy-tertile rates (``own2``), the same numbers on the opponent's moves
(``opp0``-``opp2``; players are paired by strength) and order statistics (``tmp``), combined into
feature sets (``SETS``). Per question size a level-balanced cumulative-logit model is fitted on
questions simulated from the role's cached training sample.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.bench.scoring import LEVEL_INDEX, LEVELS
from aicup_go.common.moves import game_points
from aicup_go.common.repro import derive_seed
from aicup_go.common.runs import sha256_file
from aicup_go.katago.cache import PositionCache, game_key
from aicup_go.katago.settings import check_cache_pair
from aicup_go.rank.movequality import (
    BLUNDER,
    LAMBDAS,
    NAMES,
    PHASES,
    SEVERE,
    SIZES,
    MoveQualityRank,
    check_cache_role,
    latest_cache,
    ordinal_probs,
    own_moves,
)

SKIP = 30
PH_EDGES = np.array([b for _, b in PHASES[:-1]])
RANK_EDGES = np.array([1, 2, 5, 10, 30])  # policy-rank bins 0 | 1 | 2-4 | 5-9 | 10-29 | 30+
N_BINS = len(RANK_EDGES) + 1
QS = (10, 50, 90)
WILD, OPP_DEV = 10, 5  # a "wild" own move: rank >= 10; an opponent deviation: rank >= 5
N_STATS = 9  # per phase: moves, balanced moves, and the sums behind movequality's numbers
# own0: movequality's 24 numbers on the player's moves after move 30; own1: per phase the shares
# of the policy-rank bins, the 10th / 50th / 90th percentiles of log p, and the 90th percentile of
# the balanced score loss; own2: per entropy tertile the top-1 rate and mean log p; opp0-opp2:
# the same on the opponent's moves; tmp: 7 order numbers (top-1 after an own top-1 move or not,
# rank >= 10 after an own rank >= 10, and the top-1 rate and mean log p after an opponent move
# of rank >= 5 or an opponent top-1 move).
SETS = {
    "F0": ("own0",),
    "F1": ("own0", "own1"),
    "F2": ("own0", "own1", "own2"),
    "F3": ("own0", "own1", "own2", "opp0", "opp1", "opp2"),
    "F4": ("own0", "own1", "own2", "opp0", "opp1", "opp2", "tmp"),
    "O": ("opp0",),
}
GROUPS = ("train", "all")


# ---- per-game records ----------------------------------------------------------------------

def side_stats(m: dict[str, np.ndarray]) -> np.ndarray:
    """Per phase: move count, balanced count and the sums behind ``movequality``'s 8 numbers."""
    out = np.zeros((len(PHASES), N_STATS))
    for i, (a, b) in enumerate(PHASES):
        ph = (m["t"] >= a) & (m["t"] < b)
        bal = ph & m["balanced"]
        sl = m["score_loss"][bal]
        out[i] = (ph.sum(), bal.sum(), sl.sum(), m["wr_loss"][bal].sum(), (sl > BLUNDER).sum(),
                  (sl > SEVERE).sum(), m["top1"][ph].sum(), m["logp"][ph].sum(),
                  m["entropy"][ph].sum())
    return out


def stats_features(s: np.ndarray) -> np.ndarray:
    """``movequality``'s 24 numbers (``NAMES`` per phase) from summed side statistics; NaN where
    empty."""
    out = []
    for n, nb, sl, wl, bl, sv, t1, lp, en in s:
        v = {"score_loss": sl / nb if nb else np.nan, "wr_loss": wl / nb if nb else np.nan,
             "blunder": bl / nb if nb else np.nan, "severe": sv / nb if nb else np.nan,
             "top1": t1 / n if n else np.nan, "logp": lp / n if n else np.nan,
             "entropy": en / n if n else np.nan, "balanced": nb / n if n else np.nan}
        out += [v[k] for k in NAMES]
    return np.array(out, dtype=np.float64)


def side_record(arrays: dict[str, np.ndarray], colors: np.ndarray, who: int) -> dict:
    """One side's moves after move 30: ``movequality``'s phase sums, rank-bin counts per phase,
    log p per phase, the balanced score losses, and the per-move arrays the entropy tertiles
    need."""
    m = own_moves(arrays, colors, who, SKIP)
    t = m["t"]
    ph = np.searchsorted(PH_EDGES, t, side="right")
    b = np.digitize(arrays["move_rank"][t].astype(np.int64), RANK_EDGES)
    return {"s": side_stats(m),
            "hist": np.bincount(ph * N_BINS + b, minlength=3 * N_BINS).astype(np.float64),
            "lp": [m["logp"][ph == i] for i in range(3)],
            "sl": m["score_loss"][m["balanced"]],
            "ent": m["entropy"], "top1": m["top1"], "logp": m["logp"]}


def temporal_counts(arrays: dict[str, np.ndarray], colors: np.ndarray, own: int) -> np.ndarray:
    """The counts behind the 7 order numbers (own moves after move 30)."""
    t = np.flatnonzero((colors == own) & (np.arange(len(colors)) >= SKIP))
    rank = arrays["move_rank"][t].astype(np.int64)
    top, wild = rank == 0, rank >= WILD
    a, b = top[:-1], top[1:]
    wa, wb = wild[:-1], wild[1:]
    prev_is_opp = colors[t - 1] != own
    prev = arrays["move_rank"][t - 1].astype(np.int64)
    lp = np.log(np.maximum(arrays["p_move"][t].astype(np.float64), 1e-6))
    d, s = prev_is_opp & (prev >= OPP_DEV), prev_is_opp & (prev == 0)
    return np.array([a.sum(), (a & b).sum(), (~a).sum(), (~a & b).sum(), wa.sum(),
                     (wa & wb).sum(), d.sum(), top[d].sum(), lp[d].sum(), s.sum(), top[s].sum(),
                     lp[s].sum()], dtype=np.float64)


def game_record(arrays: dict[str, np.ndarray], colors: np.ndarray, own: int) -> dict:
    if len(arrays["winrate"]) != len(colors) + 1:
        raise ValueError("cache length does not match the game")
    return {"own": side_record(arrays, colors, own), "opp": side_record(arrays, colors, 1 - own),
            "tmp": temporal_counts(arrays, colors, own)}


def finish(rec: dict, thr: np.ndarray) -> dict:
    """Entropy-tertile sums (count, top-1, log p per tertile); drops the per-move arrays."""
    for side in ("own", "opp"):
        r = rec[side]
        j = np.digitize(r["ent"], thr)  # 0 = low entropy (easy) ... 2 = high (hard)
        r["tert"] = np.array([[(j == k).sum(), r["top1"][j == k].sum(), r["logp"][j == k].sum()]
                              for k in range(3)], dtype=np.float64).ravel()
        del r["ent"], r["top1"], r["logp"]
    return rec


def _ratio(a, b) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.asarray(a, dtype=np.float64) / np.asarray(b, dtype=np.float64)
    return np.where(np.isfinite(out), out, np.nan)


def side_blocks(recs: list[dict], side: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f0 = stats_features(sum(r[side]["s"] for r in recs))
    hist = sum(r[side]["hist"] for r in recs).reshape(3, N_BINS)
    share = _ratio(hist, hist.sum(axis=1, keepdims=True)).ravel()
    q = []
    for i in range(3):
        x = np.concatenate([r[side]["lp"][i] for r in recs])
        q += list(np.percentile(x, QS)) if len(x) else [np.nan] * len(QS)
    sl = np.concatenate([r[side]["sl"] for r in recs])
    f1 = np.concatenate([share, q, [np.percentile(sl, 90) if len(sl) else np.nan]])
    tt = sum(r[side]["tert"] for r in recs).reshape(3, 3)
    f2 = np.concatenate([_ratio(tt[:, 1], tt[:, 0]), _ratio(tt[:, 2], tt[:, 0])])
    return f0, f1, f2


def question_blocks(recs: list[dict]) -> dict[str, np.ndarray]:
    o0, o1, o2 = side_blocks(recs, "own")
    p0, p1, p2 = side_blocks(recs, "opp")
    c = sum(r["tmp"] for r in recs)
    tmp = _ratio([c[1], c[3], c[5], c[7], c[8], c[10], c[11]],
                 [c[0], c[2], c[4], c[6], c[6], c[9], c[9]])
    return {"own0": o0, "own1": o1, "own2": o2, "opp0": p0, "opp1": p1, "opp2": p2, "tmp": tmp}


def design(blocks: dict[str, np.ndarray], feature_set: str) -> np.ndarray:
    return np.concatenate([blocks[b] for b in SETS[feature_set]], axis=-1)


# ---- the ordinal model, every level weighted equally ---------------------------------------

def fit_ordinal_weighted(x: np.ndarray, y: np.ndarray, lam: float, sw: np.ndarray):
    """``movequality.fit_ordinal`` with per-question weights (weighted mean log likelihood)."""
    import torch

    X = torch.tensor(x, dtype=torch.float64)
    Y = torch.tensor(y, dtype=torch.long)
    W = torch.tensor(sw / sw.sum(), dtype=torch.float64)
    w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    first = torch.tensor([-4.0], dtype=torch.float64, requires_grad=True)
    steps = torch.full((len(LEVELS) - 2,), float(np.log(np.e - 1)), dtype=torch.float64,
                       requires_grad=True)
    opt = torch.optim.LBFGS([w, first, steps], max_iter=1000, tolerance_grad=1e-10,
                            tolerance_change=1e-14, line_search_fn="strong_wolfe")

    def thresholds():
        return torch.cumsum(torch.cat([first, torch.nn.functional.softplus(steps)]), 0)

    def closure():
        opt.zero_grad()
        cdf = torch.sigmoid(thresholds()[None, :] - (X @ w)[:, None])
        zeros, ones = torch.zeros(len(X), 1, dtype=X.dtype), torch.ones(len(X), 1, dtype=X.dtype)
        p = torch.diff(torch.cat([zeros, cdf, ones], dim=1), dim=1).clamp_min(1e-12)
        loss = -(W * torch.log(p[torch.arange(len(Y)), Y])).sum() + lam * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy().copy(), thresholds().detach().numpy().copy()


def fit_size_balanced(x: np.ndarray, y: np.ndarray, held: np.ndarray) -> dict:
    """``movequality``'s per-size fit with every level weighted equally."""
    counts = np.bincount(y, minlength=len(LEVELS)).astype(np.float64)
    sw = (len(y) / (np.count_nonzero(counts) * np.maximum(counts, 1)))[y]
    mean = np.nanmean(x, axis=0)
    mean = np.where(np.isnan(mean), 0.0, mean)
    std = np.nanstd(x, axis=0)
    std = np.where(std > 0, std, 1.0)
    z = np.nan_to_num((x - mean) / std)
    best = (np.nan, 1e-2)
    for lam in LAMBDAS:
        w, theta = fit_ordinal_weighted(z[~held], y[~held], lam, sw[~held])
        p = ordinal_probs(z[held], w, theta)
        nll = float((-np.log(p[np.arange(held.sum()), y[held]]) * sw[held]).sum()
                    / sw[held].sum())
        if np.isnan(best[0]) or nll < best[0]:
            best = (nll, lam)
    w, theta = fit_ordinal_weighted(z, y, best[1], sw)
    return {"mean": mean, "std": std, "w": w, "theta": theta, "lam": best[1],
            "held_nll": best[0], "questions": len(y)}


# ---- the method ----------------------------------------------------------------------------

class RicherMoveQualityRank:
    task = "rank"
    needs_training_data = True

    def __init__(self, layer: str = "dev", role: str = "M_A", runs: str = "runs",
                 net: str = "g170e-b20", features: str = "F3", groups: str = "train",
                 balanced: bool = True, seed: int = 0, holdout: float = 0.2,
                 players_csv: str = "data/bench/v1.0/split/players.csv",
                 train_cache: str | None = None, exam_cache: str | None = None) -> None:
        if features not in SETS:
            raise ValueError(f"features must be one of {sorted(SETS)}")
        if groups not in GROUPS:
            raise ValueError(f"groups must be one of {GROUPS}")
        self.features, self.groups, self.balanced = features, groups, balanced
        self.seed, self.holdout = seed, holdout
        self.net, self.players_csv = net, players_csv
        self.train_dir = Path(train_cache) if train_cache else latest_cache(
            runs, f"katago-{net}-train-{role}")
        self.exam_dir = Path(exam_cache) if exam_cache else latest_cache(
            runs, f"katago-{net}-exam-{layer}")
        check_cache_pair(self.train_dir, self.exam_dir)  # both caches built alike
        self.models: dict[int, dict] = {}
        self.thr = np.zeros(2)
        self.name = "rc-plus"

    def params(self) -> dict[str, object]:
        return {"net": self.net, "features": self.features, "groups": self.groups,
                "balanced": self.balanced, "seed": self.seed, "holdout": self.holdout, "skip_first": SKIP,
                "entropy_tertiles": [float(t) for t in self.thr],
                "train_cache": self.train_dir.name,
                "train_cache_sha256": sha256_file(self.train_dir / "positions.npz"),
                "exam_cache": self.exam_dir.name,
                "exam_cache_sha256": sha256_file(self.exam_dir / "positions.npz"),
                "models": {str(k): {"lambda": m["lam"], "held_nll": round(m["held_nll"], 4),
                                    "questions": m["questions"]}
                           for k, m in self.models.items()}}

    def _held_out(self, pid: str) -> bool:  # as MoveQualityRank._held_out
        h = hashlib.blake2b(f"rc|{self.seed}|{pid}".encode(), digest_size=8).digest()
        return int.from_bytes(h, "little") % 1000 < self.holdout * 1000

    def _record(self, cache: PositionCache, sgf: str, color: str) -> dict:
        arrays = cache.game(sgf)
        if arrays is None:
            raise KeyError(f"game {game_key(sgf)} is not in the KataGo cache")
        colors, _ = game_points(sgf)
        return game_record(arrays, colors, 0 if color == "B" else 1)

    def fit(self, corpus, mask) -> None:
        check_cache_role(self.train_dir, mask)
        cache = PositionCache(self.train_dir / "positions.npz")
        rows = [int(r) for r in np.flatnonzero(mask) if game_key(corpus.sgf[r]) in cache.index]
        if len(rows) != len(cache):
            raise ValueError(f"{len(cache) - len(rows)} cached training games are not training "
                             "rows of this model role")
        if self.groups == "train":
            with open(self.players_csv, newline="", encoding="utf-8") as f:
                group = {r["player_id"]: r["group"] for r in csv.DictReader(f)}
            rows = [r for r in rows if group.get(corpus.player_id[r]) == "train"]
        rows.sort(key=lambda r: (LEVEL_INDEX[corpus.level[r]], corpus.game_id[r]))
        by_player: dict[str, list[int]] = {}
        for r in rows:
            by_player.setdefault(corpus.player_id[r], []).append(r)
        level = {p: LEVEL_INDEX[corpus.level[rs[0]]] for p, rs in by_player.items()}
        recs = {r: self._record(cache, corpus.sgf[r], corpus.color[r]) for r in rows}
        own_ent = np.concatenate([recs[r]["own"]["ent"] for r in rows])
        self.thr = np.quantile(own_ent, [1 / 3, 2 / 3])
        for r in rows:
            finish(recs[r], self.thr)
        for k in SIZES:
            x, y, held = [], [], []
            for p in sorted(by_player):
                rs = by_player[p]
                order = np.random.default_rng(derive_seed(self.seed, "rc", k, p)).permutation(
                    len(rs))
                for i in range(len(rs) // k):
                    qb = question_blocks([recs[rs[j]] for j in order[i * k:(i + 1) * k]])
                    x.append(design(qb, self.features))
                    y.append(level[p])
                    held.append(self._held_out(p))
            if len(y) >= 2:
                fit = fit_size_balanced if self.balanced else (
                    lambda *a: MoveQualityRank._fit_size(None, *a))
                self.models[k] = fit(np.array(x), np.array(y, dtype=np.int64),
                                     np.array(held, dtype=bool))
        if not self.models:
            raise ValueError("no training questions: too few cached games per player")

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], np.ndarray]]:
        """Per pool: question ids and (questions x 10) level probabilities."""
        if not hasattr(self, "_exam"):
            self._exam = PositionCache(self.exam_dir / "positions.npz")
        out = {}
        for pool, qs in inp.questions.items():
            probs = []
            for q in qs:
                recs = [finish(self._record(self._exam, s, c), self.thr)
                        for s, c in zip(q.sgfs, q.colors)]
                x = design(question_blocks(recs), self.features)
                m = self.models[min(self.models, key=lambda k: (abs(k - len(q.sgfs)), k))]
                z = np.nan_to_num((x - m["mean"]) / m["std"])
                probs.append(ordinal_probs(z[None, :], m["w"], m["theta"])[0])
            out[pool] = ([q.question_id for q in qs], np.array(probs))
        return out
