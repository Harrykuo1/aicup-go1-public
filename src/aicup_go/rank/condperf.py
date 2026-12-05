"""Conditional performance for `rank`: how well a player does in the positions they meet,
against what each level does in the same kind of position.

Each own move after move 30 gets difficulty clues of the position before it (``CLUES``) and its
outcome (``OUTCOMES``: policy rank, points lost); per level and outcome a ridge multinomial
logistic model (``CondModel``) gives P(outcome | difficulty). A question's mean log probability
under each level, plus the difficulty it met (``MET``), goes to ``rank.richer``'s ordinal head.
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
from aicup_go.rank.movequality import SIZES, check_cache_role, latest_cache, ordinal_probs
from aicup_go.rank.richer import fit_size_balanced

N_LEVELS = len(LEVELS)
SKIP = 30
# Difficulty clues of the position before a move (entropy, p_top and stdev cut at training-move
# quantiles; move number and |lead| at fixed edges), the move's outcomes (policy rank, points
# lost), and MET: the difficulty a question's player met.
CLUES = ("entropy", "p_top", "move", "closeness", "stdev")
QUANTILE_BINS = {"entropy": 8, "p_top": 8, "stdev": 5}
FIXED_EDGES = {"move": np.array([60, 100, 150, 200]), "closeness": np.array([2, 5, 10, 20])}
OUTCOMES = {"rank": np.array([1, 2, 5, 10, 30]), "loss": np.array([0.5, 1.5, 3.0, 6.0, 10.0])}
N_CLASSES = 6
MET = ("entropy", "p_top", "abs_lead", "stdev", "close", "late")
CLOSE, LATE = 5.0, 150
FOLDS = 5
LAMBDA = 1e-3  # ridge of the per-level models (per move; the data are millions of moves)


# ---- per-move records ----------------------------------------------------------------------

def move_records(arrays: dict[str, np.ndarray], colors: np.ndarray, own: int) -> dict:
    """The player's moves after move 30: the difficulty before each move and its outcome."""
    if len(arrays["winrate"]) != len(colors) + 1:
        raise ValueError("cache length does not match the game")
    t = np.flatnonzero((colors == own) & (np.arange(len(colors)) >= SKIP))
    side = 1.0 if own == 0 else -1.0  # the cache holds Black's lead
    lead = arrays["lead"].astype(np.float64)
    return {
        "entropy": arrays["entropy"][t].astype(np.float64),
        "p_top": arrays["p_top"][t].astype(np.float64),
        "move": t.astype(np.float64),
        "closeness": np.abs(lead[t]),
        "stdev": arrays["score_stdev"][t].astype(np.float64),
        "rank": arrays["move_rank"][t].astype(np.float64),
        "loss": np.clip(side * (lead[t] - lead[t + 1]), 0.0, None),
    }


def concat(records: list[dict]) -> dict:
    return {k: np.concatenate([r[k] for r in records]) for k in records[0]}


class Binner:
    """Bin edges of the difficulty clues (quantiles of training moves where not fixed)."""

    def __init__(self, moves: dict | None = None) -> None:
        self.edges = dict(FIXED_EDGES)
        if moves is not None:
            for k, n in QUANTILE_BINS.items():
                self.edges[k] = np.unique(np.quantile(moves[k], np.arange(1, n) / n))
        self.sizes = {k: len(self.edges[k]) + 1 for k in CLUES}
        self.width = sum(self.sizes.values())

    def bins(self, moves: dict) -> np.ndarray:
        """(moves, clues) bin index of every clue."""
        return np.stack([np.digitize(moves[k], self.edges[k]) for k in CLUES], 1)

    def onehot(self, bins: np.ndarray) -> np.ndarray:
        """Additive design: one column per bin of every clue, plus the intercept."""
        x = np.zeros((len(bins), self.width + 1))
        x[:, -1] = 1.0
        offset = 0
        for j, k in enumerate(CLUES):
            x[np.arange(len(bins)), offset + bins[:, j]] = 1.0
            offset += self.sizes[k]
        return x


def outcomes(moves: dict) -> np.ndarray:
    """(moves, 2) class of every outcome."""
    return np.stack([np.digitize(moves[k], e) for k, e in OUTCOMES.items()], 1)


# ---- the per-level models ------------------------------------------------------------------

def fit_multinomial(x: np.ndarray, counts: np.ndarray, lam: float) -> np.ndarray:
    """Weights (features, classes) of a multinomial logistic model fitted to outcome
    ``counts`` (cells, classes) of the design rows ``x`` (cells, features); class 0 is the
    reference; ridge ``lam`` per observation on every weight but the intercept's (float64
    L-BFGS on the CPU, deterministic)."""
    import torch

    X = torch.tensor(x, dtype=torch.float64)
    C = torch.tensor(counts, dtype=torch.float64)
    n = float(counts.sum())
    w = torch.zeros(x.shape[1], counts.shape[1] - 1, dtype=torch.float64, requires_grad=True)
    pen = torch.ones(x.shape[1], 1, dtype=torch.float64)
    pen[-1] = 0.0
    opt = torch.optim.LBFGS([w], max_iter=500, tolerance_grad=1e-10, tolerance_change=1e-14,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = torch.cat([torch.zeros(len(X), 1, dtype=X.dtype), X @ w], 1)
        loss = -(C * torch.log_softmax(logits, 1)).sum() / n + lam * (pen * w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return np.concatenate([np.zeros((x.shape[1], 1)), w.detach().numpy()], 1)


class CondModel:
    """Per level and outcome, P(outcome class | difficulty bins)."""

    def __init__(self, binner: Binner, condition: bool = True, lam: float = LAMBDA) -> None:
        self.binner, self.condition, self.lam = binner, condition, lam
        self.w: np.ndarray | None = None  # (levels, outcomes, features, classes)

    def _design(self, bins: np.ndarray) -> np.ndarray:
        x = self.binner.onehot(bins)
        return x if self.condition else x[:, -1:]

    def fit(self, bins: np.ndarray, outs: np.ndarray, level: np.ndarray) -> CondModel:
        """``bins`` (moves, clues), ``outs`` (moves, 2) and the mover's ``level``."""
        width = self.binner.width + 1 if self.condition else 1
        self.w = np.zeros((N_LEVELS, len(OUTCOMES), width, N_CLASSES))
        for lv in range(N_LEVELS):
            m = level == lv
            if not m.any():
                continue
            cells, inv = np.unique(bins[m], axis=0, return_inverse=True)
            x = self._design(cells)
            for j in range(len(OUTCOMES)):
                counts = np.zeros((len(cells), N_CLASSES))
                np.add.at(counts, (inv.ravel(), outs[m, j]), 1.0)
                self.w[lv, j] = fit_multinomial(x, counts, self.lam)
        return self

    def loglik(self, bins: np.ndarray, outs: np.ndarray) -> np.ndarray:
        """(moves, outcomes, levels) log probability of every move's outcome classes."""
        x = self._design(bins)
        out = np.zeros((len(bins), len(OUTCOMES), N_LEVELS))
        for j in range(len(OUTCOMES)):
            logits = np.einsum("nf,lfc->nlc", x, self.w[:, j])
            logits -= logits.max(2, keepdims=True)
            logp = logits - np.log(np.exp(logits).sum(2, keepdims=True))
            out[:, j] = logp[np.arange(len(bins)), :, outs[:, j]]
        return out


def question_features(ll: np.ndarray, moves: dict, likelihood: bool = True) -> np.ndarray:
    """A question's numbers from its moves' log likelihoods ``ll`` (moves, outcomes, levels)
    and difficulty: per outcome the mean log probability under each level, centred over the
    levels, and the centre; then the difficulty the player met (``MET``)."""
    met = np.array([moves["entropy"].mean(), moves["p_top"].mean(),
                    np.minimum(moves["closeness"], 30.0).mean(), moves["stdev"].mean(),
                    (moves["closeness"] <= CLOSE).mean(), (moves["move"] >= LATE).mean()])
    if not likelihood:
        return met
    mean = ll.mean(0)  # (outcomes, levels)
    centre = mean.mean(1, keepdims=True)
    return np.concatenate([(mean - centre).ravel(), centre.ravel(), met])


# ---- the method ----------------------------------------------------------------------------

class ConditionalPerformanceRank:
    """Bench predictor. ``condition=False`` drops the difficulty (each level's plain outcome
    distribution) and ``likelihood=False`` keeps only the difficulty met: two controls. The
    per-level models behind the training questions are cross-fitted (5 folds of players); those
    for the exam use all training players."""

    task = "rank"
    needs_training_data = True

    def __init__(self, layer: str = "dev", role: str = "M_A", runs: str = "runs",
                 net: str = "g170e-b20", condition: bool = True, likelihood: bool = True,
                 shuffle_levels: bool = False, seed: int = 0, holdout: float = 0.2,
                 lam: float = LAMBDA, players_csv: str = "data/bench/v1.0/split/players.csv",
                 train_cache: str | None = None, exam_cache: str | None = None) -> None:
        self.condition, self.likelihood = condition, likelihood
        self.shuffle_levels, self.seed, self.holdout, self.lam = shuffle_levels, seed, holdout, lam
        self.net, self.players_csv = net, players_csv
        self.train_dir = Path(train_cache) if train_cache else latest_cache(
            runs, f"katago-{net}-train-{role}")
        self.exam_dir = Path(exam_cache) if exam_cache else latest_cache(
            runs, f"katago-{net}-exam-{layer}")
        self.heads: dict[int, dict] = {}
        self.name = "rank-condperf"

    def params(self) -> dict[str, object]:
        return {"net": self.net, "condition": self.condition, "likelihood": self.likelihood,
                "shuffle_levels": self.shuffle_levels, "seed": self.seed,
                "holdout": self.holdout, "lam": self.lam, "skip_first": SKIP,
                "edges": {k: [float(v) for v in e] for k, e in self.binner.edges.items()}
                if hasattr(self, "binner") else None,
                "train_cache": self.train_dir.name,
                "train_cache_sha256": sha256_file(self.train_dir / "positions.npz"),
                "exam_cache": self.exam_dir.name,
                "exam_cache_sha256": sha256_file(self.exam_dir / "positions.npz"),
                "heads": {str(k): {"lambda": m["lam"], "held_nll": round(m["held_nll"], 4),
                                   "questions": m["questions"]}
                          for k, m in self.heads.items()}}

    def _held_out(self, pid: str) -> bool:  # as rank.richer: 20% of the players tune the penalty
        h = hashlib.blake2b(f"rc|{self.seed}|{pid}".encode(), digest_size=8).digest()
        return int.from_bytes(h, "little") % 1000 < self.holdout * 1000

    @staticmethod
    def _fold(pid: str) -> int:
        h = hashlib.blake2b(f"condperf-fold|{pid}".encode(), digest_size=8).digest()
        return int.from_bytes(h, "little") % FOLDS

    @staticmethod
    def _record(cache: PositionCache, sgf: str, color: str) -> dict:
        arrays = cache.game(sgf)
        if arrays is None:
            raise KeyError(f"game {game_key(sgf)} is not in the KataGo cache")
        colors, _ = game_points(sgf)
        return move_records(arrays, colors, 0 if color == "B" else 1)

    def _features(self, model: CondModel | None, recs: list[dict]) -> np.ndarray:
        moves = concat(recs)
        if not len(moves["rank"]):
            n = 2 * N_LEVELS + 2 + len(MET) if self.likelihood else len(MET)
            return np.full(n, np.nan)
        bins = self.binner.bins(moves)
        ll = model.loglik(bins, outcomes(moves)) if self.likelihood else None
        return question_features(ll, moves, self.likelihood)

    def fit(self, corpus, mask) -> None:
        check_cache_role(self.train_dir, mask)
        cache = PositionCache(self.train_dir / "positions.npz")
        rows = [int(r) for r in np.flatnonzero(mask) if game_key(corpus.sgf[r]) in cache.index]
        if len(rows) != len(cache):
            raise ValueError(f"{len(cache) - len(rows)} cached training games are not training "
                             "rows of this model role")
        with open(self.players_csv, newline="", encoding="utf-8") as f:
            group = {r["player_id"]: r["group"] for r in csv.DictReader(f)}
        rows = [r for r in rows if group.get(corpus.player_id[r]) == "train"]
        rows.sort(key=lambda r: (LEVEL_INDEX[corpus.level[r]], corpus.game_id[r]))
        by_player: dict[str, list[int]] = {}
        for r in rows:
            by_player.setdefault(corpus.player_id[r], []).append(r)
        players = sorted(by_player)
        level = {p: LEVEL_INDEX[corpus.level[by_player[p][0]]] for p in players}
        if self.shuffle_levels:  # negative control: every player gets another player's level
            perm = np.random.default_rng(self.seed).permutation(len(players))
            level = {p: level[players[j]] for p, j in zip(players, perm)}
        recs = {r: self._record(cache, corpus.sgf[r], corpus.color[r]) for r in rows}
        self.binner = Binner(concat(list(recs.values())))
        owner = {r: p for p, rs in by_player.items() for r in rs}

        def moves_of(rs):
            m = concat([recs[r] for r in rs])
            lv = np.concatenate([np.full(len(recs[r]["rank"]), level[owner[r]]) for r in rs])
            return self.binner.bins(m), outcomes(m), lv

        folds = {p: self._fold(p) for p in players}
        self.model, fold_models = None, [None] * FOLDS
        if self.likelihood:  # the difficulty-only control needs no per-level models
            self.model = CondModel(self.binner, self.condition, self.lam).fit(*moves_of(rows))
            fold_models = [CondModel(self.binner, self.condition, self.lam)
                           .fit(*moves_of([r for r in rows if folds[owner[r]] != f]))
                           for f in range(FOLDS)]
        for k in SIZES:
            x, y, held = [], [], []
            for p in players:
                rs = by_player[p]
                order = np.random.default_rng(derive_seed(self.seed, "rc", k, p)).permutation(
                    len(rs))
                for i in range(len(rs) // k):
                    chunk = [recs[rs[j]] for j in order[i * k:(i + 1) * k]]
                    x.append(self._features(fold_models[folds[p]], chunk))
                    y.append(level[p])
                    held.append(self._held_out(p))
            if len(y) >= 2:
                self.heads[k] = fit_size_balanced(np.array(x), np.array(y, dtype=np.int64),
                                                  np.array(held, dtype=bool))
        if not self.heads:
            raise ValueError("no training questions: too few cached games per player")

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], np.ndarray]]:
        """Per pool: question ids and (questions x 10) level probabilities."""
        if not hasattr(self, "_exam"):
            self._exam = PositionCache(self.exam_dir / "positions.npz")
        out = {}
        for pool, qs in inp.questions.items():
            probs = []
            for q in qs:
                recs = [self._record(self._exam, s, c) for s, c in zip(q.sgfs, q.colors)]
                x = self._features(self.model, recs)
                m = self.heads[min(self.heads, key=lambda k: (abs(k - len(q.sgfs)), k))]
                z = np.nan_to_num((x - m["mean"]) / m["std"])
                probs.append(ordinal_probs(z[None, :], m["w"], m["theta"])[0])
            out[pool] = ([q.question_id for q in qs], np.array(probs))
        return out
