"""How good every move is, judged by KataGo (`rank`).

From the KataGo cache, each own move's score and win-rate loss, first-choice flag, probability
and policy entropy; a question's games become 24 numbers (8 per game phase; losses over balanced
positions only). Per question size a cumulative-logit regression maps them to 10 level
probabilities, fitted on simulated questions with the L2 penalty chosen on held-out players.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.bench.scoring import LEVEL_INDEX, LEVELS, rank_question_score
from aicup_go.common.moves import game_points
from aicup_go.common.repro import derive_seed
from aicup_go.common.runs import sha256_file
from aicup_go.katago.cache import PositionCache, game_key
from aicup_go.katago.settings import check_cache_pair
from aicup_go.rank.decision import choose_level

N_LEVELS = len(LEVELS)
SIZES = (5, 10, 15, 20)
PHASES = ((0, 40), (40, 120), (120, 1_000_000))  # move indices, 0-based
BALANCED = 10.0  # points
BLUNDER, SEVERE = 3.0, 10.0  # points
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1)
NAMES = ("score_loss", "wr_loss", "blunder", "severe", "top1", "logp", "entropy", "balanced")
FEATURE_SETS = {
    "all": NAMES,
    "loss": ("score_loss", "wr_loss", "blunder", "severe"),
    "policy": ("top1", "logp", "entropy"),
}


def own_moves(arrays: dict[str, np.ndarray], colors: np.ndarray, own: int,
              skip_first: int = 0) -> dict[str, np.ndarray]:
    """Per own move: index, losses (from the mover's side), first-choice flag, log probability,
    entropy and whether the position before it was balanced."""
    t = np.flatnonzero((colors == own) & (np.arange(len(colors)) >= skip_first))
    side = 1.0 if own == 0 else -1.0  # the cache holds Black's lead and win rate
    lead = arrays["lead"].astype(np.float64)
    wr = arrays["winrate"].astype(np.float64)
    return {
        "t": t,
        "score_loss": np.clip(side * (lead[t] - lead[t + 1]), -10.0, 30.0),
        "wr_loss": np.clip(side * (wr[t] - wr[t + 1]), -0.2, 0.5),
        "balanced": np.abs(lead[t]) <= BALANCED,
        "top1": arrays["move_rank"][t] == 0,
        "logp": np.log(np.maximum(arrays["p_move"][t].astype(np.float64), 1e-6)),
        "entropy": arrays["entropy"][t].astype(np.float64),
    }


def _mean(x: np.ndarray) -> float:
    return float(x.mean()) if len(x) else np.nan


def question_features(moves: list[dict[str, np.ndarray]], names=NAMES) -> np.ndarray:
    """The question's numbers, phase by phase (NaN where a phase has no moves)."""
    m = {k: np.concatenate([g[k] for g in moves]) for k in moves[0]}
    out = []
    for a, b in PHASES:
        ph = (m["t"] >= a) & (m["t"] < b)
        bal = ph & m["balanced"]
        sl = m["score_loss"][bal]
        vals = {
            "score_loss": _mean(sl), "wr_loss": _mean(m["wr_loss"][bal]),
            "blunder": _mean(sl > BLUNDER), "severe": _mean(sl > SEVERE),
            "top1": _mean(m["top1"][ph]), "logp": _mean(m["logp"][ph]),
            "entropy": _mean(m["entropy"][ph]),
            "balanced": bal.sum() / ph.sum() if ph.any() else np.nan,
        }
        out += [vals[k] for k in names]
    return np.array(out, dtype=np.float64)


def ordinal_probs(x: np.ndarray, w: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """P(level) under the cumulative logit model P(y <= k) = sigmoid(theta_k - x w)."""
    cdf = 1.0 / (1.0 + np.exp(-(theta[None, :] - (x @ w)[:, None])))
    p = np.diff(np.concatenate([np.zeros((len(x), 1)), cdf, np.ones((len(x), 1))], axis=1),
                axis=1)
    return np.clip(p, 1e-12, None) / np.clip(p, 1e-12, None).sum(axis=1, keepdims=True)


def fit_ordinal(x: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Weights and increasing thresholds minimising the mean negative log likelihood plus
    ``lam * |w|^2`` (float64 L-BFGS on the CPU, deterministic)."""
    import torch

    X = torch.tensor(x, dtype=torch.float64)
    Y = torch.tensor(y, dtype=torch.long)
    w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    first = torch.tensor([-4.0], dtype=torch.float64, requires_grad=True)
    steps = torch.full((N_LEVELS - 2,), float(np.log(np.e - 1)), dtype=torch.float64,
                       requires_grad=True)  # softplus^-1(1): thresholds start 1 apart
    opt = torch.optim.LBFGS([w, first, steps], max_iter=1000, tolerance_grad=1e-10,
                            tolerance_change=1e-14, line_search_fn="strong_wolfe")

    def thresholds():
        return torch.cumsum(torch.cat([first, torch.nn.functional.softplus(steps)]), 0)

    def closure():
        opt.zero_grad()
        cdf = torch.sigmoid(thresholds()[None, :] - (X @ w)[:, None])
        zeros, ones = torch.zeros(len(X), 1, dtype=X.dtype), torch.ones(len(X), 1, dtype=X.dtype)
        p = torch.diff(torch.cat([zeros, cdf, ones], dim=1), dim=1).clamp_min(1e-12)
        loss = -torch.log(p[torch.arange(len(Y)), Y]).mean() + lam * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy().copy(), thresholds().detach().numpy().copy()


def check_cache_role(train_dir: Path, mask: np.ndarray) -> None:
    """The training cache must be built for exactly this model role: a cache of a
    smaller role (e.g. M_A) would also pass the membership check under ``final``."""
    from aicup_go.bench.roles import mask_fingerprint
    inputs = json.loads((train_dir / "inputs.json").read_text(encoding="utf-8"))
    if inputs.get("train_mask_sha256") != mask_fingerprint(mask):
        raise ValueError(f"the KataGo training cache {train_dir.name} was built for another "
                         "model role")


def latest_cache(runs: str | Path, slug: str) -> Path:
    """The newest complete, full-size cache run named ``*_rank_<slug>``."""
    for d in sorted(Path(runs).glob(f"*_rank_{slug}"), reverse=True):
        if not (d / "summary.json").exists() or not (d / "positions.npz").exists():
            continue
        if "limit" in json.loads((d / "inputs.json").read_text(encoding="utf-8")):
            continue  # a smoke test
        return d
    raise FileNotFoundError(f"no complete KataGo cache {slug} under {runs} "
                            "(built by katago.cache build)")


class MoveQualityRank:
    task = "rank"
    needs_training_data = True

    def __init__(self, layer: str = "dev", role: str = "M_A", runs: str = "runs",
                 net: str = "g170e-b20", features: str = "all", skip_first: int = 0,
                 shuffle_levels: bool = False, seed: int = 0, holdout: float = 0.2,
                 train_cache: str | None = None, exam_cache: str | None = None) -> None:
        if features not in FEATURE_SETS:
            raise ValueError(f"features must be one of {sorted(FEATURE_SETS)}")
        self.names = FEATURE_SETS[features]
        self.features, self.skip_first = features, skip_first
        self.shuffle_levels, self.seed, self.holdout = shuffle_levels, seed, holdout
        self.net = net
        self.train_dir = Path(train_cache) if train_cache else latest_cache(
            runs, f"katago-{net}-train-{role}")
        self.exam_dir = Path(exam_cache) if exam_cache else latest_cache(
            runs, f"katago-{net}-exam-{layer}")
        check_cache_pair(self.train_dir, self.exam_dir)  # both caches built alike
        self.models: dict[int, dict[str, np.ndarray | float]] = {}
        self.name = "rc"

    def params(self) -> dict[str, object]:
        return {"net": self.net, "features": self.features, "skip_first": self.skip_first,
                "shuffle_levels": self.shuffle_levels, "seed": self.seed,
                "holdout": self.holdout,
                "train_cache": self.train_dir.name,
                "train_cache_sha256": sha256_file(self.train_dir / "positions.npz"),
                "exam_cache": self.exam_dir.name,
                "exam_cache_sha256": sha256_file(self.exam_dir / "positions.npz"),
                "models": {str(k): {"lambda": m["lam"], "held_nll": round(m["held_nll"], 4),
                                    "questions": m["questions"],
                                    **{f: round(m[f], 4) for f in m if f.startswith("held_score")}}
                           for k, m in self.models.items()},
                "level_trends": getattr(self, "train_stats", None)}

    # ---- features -------------------------------------------------------------------------

    def _moves(self, cache: PositionCache, sgf: str, color: str) -> dict[str, np.ndarray]:
        arrays = cache.game(sgf)
        if arrays is None:
            raise KeyError(f"game {game_key(sgf)} is not in the KataGo cache")
        colors, _ = game_points(sgf)
        return own_moves(arrays, colors, 0 if color == "B" else 1, self.skip_first)

    def _held_out(self, pid: str) -> bool:
        h = hashlib.blake2b(f"rc|{self.seed}|{pid}".encode(), digest_size=8).digest()
        return int.from_bytes(h, "little") % 1000 < self.holdout * 1000

    # ---- training -------------------------------------------------------------------------

    def fit(self, corpus, mask) -> None:
        check_cache_role(self.train_dir, mask)
        cache = PositionCache(self.train_dir / "positions.npz")
        rows = [int(r) for r in np.flatnonzero(mask) if game_key(corpus.sgf[r]) in cache.index]
        if len(rows) != len(cache):
            raise ValueError(f"{len(cache) - len(rows)} cached training games are not training "
                             "rows of this model role")
        by_player: dict[str, list[int]] = {}
        for r in rows:
            by_player.setdefault(corpus.player_id[r], []).append(r)
        players = sorted(by_player)
        level = {p: LEVEL_INDEX[corpus.level[by_player[p][0]]] for p in players}
        if self.shuffle_levels:  # negative control: every player gets another player's level
            perm = np.random.default_rng(self.seed).permutation(len(players))
            level = {p: level[players[j]] for p, j in zip(players, perm)}
        moves = {r: self._moves(cache, corpus.sgf[r], corpus.color[r]) for r in rows}
        self.train_stats = self._level_trends(moves, by_player, level)
        for k in SIZES:
            x, y, held = self._questions(k, by_player, moves, level)
            if len(y) >= 2:  # sizes with no simulated questions get no model
                self.models[k] = self._fit_size(x, y, held)
        if not self.models:
            raise ValueError("no training questions: too few cached games per player")

    def _questions(self, k: int, by_player, moves, level):
        """Simulated questions of ``k`` games: each player's games, shuffled, cut into disjoint
        groups of ``k``."""
        x, y, held = [], [], []
        for p in sorted(by_player):
            rs = by_player[p]
            order = np.random.default_rng(derive_seed(self.seed, "rc", k, p)).permutation(len(rs))
            for i in range(len(rs) // k):
                chunk = [rs[j] for j in order[i * k:(i + 1) * k]]
                x.append(question_features([moves[r] for r in chunk], self.names))
                y.append(level[p])
                held.append(self._held_out(p))
        return np.array(x), np.array(y, dtype=np.int64), np.array(held, dtype=bool)

    def _fit_size(self, x: np.ndarray, y: np.ndarray, held: np.ndarray) -> dict:
        mean = np.nanmean(x, axis=0)
        mean = np.where(np.isnan(mean), 0.0, mean)  # a feature no question has
        std = np.nanstd(x, axis=0)
        std = np.where(std > 0, std, 1.0)
        z = np.nan_to_num((x - mean) / std)
        best = (np.nan, 1e-2, None)  # without held-out players the penalty is not tuned
        if held.any() and (~held).sum() >= 2:
            for lam in LAMBDAS:
                w, theta = fit_ordinal(z[~held], y[~held], lam)
                p = ordinal_probs(z[held], w, theta)
                nll = float(-np.log(p[np.arange(held.sum()), y[held]]).mean())
                if np.isnan(best[0]) or nll < best[0]:
                    best = (nll, lam, p)
        w, theta = fit_ordinal(z, y, best[1])
        out = {"mean": mean, "std": std, "w": w, "theta": theta, "lam": best[1],
               "held_nll": best[0], "questions": len(y)}
        if best[2] is not None:  # official score on held-out training players (a diagnostic)
            truth = [LEVELS[i] for i in y[held]]
            for rule, pick in (("argmax", np.argmax(best[2], axis=1)),
                               ("expected", choose_level(best[2]))):
                out[f"held_score_{rule}"] = float(np.mean(
                    [rank_question_score(a, LEVELS[j]) for a, j in zip(truth, pick)]))
        return out

    @staticmethod
    def _level_trends(moves, by_player, level) -> dict[str, list[float]]:
        """Mean balanced score loss and first-choice rate per level."""
        loss = [[] for _ in range(N_LEVELS)]
        top1 = [[] for _ in range(N_LEVELS)]
        for p, rs in by_player.items():
            for r in rs:
                m = moves[r]
                loss[level[p]].append(m["score_loss"][m["balanced"]])
                top1[level[p]].append(m["top1"])
        return {"score_loss": [float(np.concatenate(v).mean()) if v else np.nan for v in loss],
                "top1": [float(np.concatenate(v).mean()) if v else np.nan for v in top1]}

    # ---- prediction -----------------------------------------------------------------------

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], np.ndarray]]:
        """Per pool: question ids and (questions x 10) level probabilities."""
        if not hasattr(self, "_exam"):
            self._exam = PositionCache(self.exam_dir / "positions.npz")
        out = {}
        for pool, qs in inp.questions.items():
            probs = []
            for q in qs:
                x = question_features([self._moves(self._exam, s, c)
                                       for s, c in zip(q.sgfs, q.colors)], self.names)
                m = self.models[min(self.models, key=lambda k: (abs(k - len(q.sgfs)), k))]
                z = np.nan_to_num((x - m["mean"]) / m["std"])
                probs.append(ordinal_probs(z[None, :], m["w"], m["theta"])[0])
            out[pool] = ([q.question_id for q in qs], np.array(probs))
        return out
