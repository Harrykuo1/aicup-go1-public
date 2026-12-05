"""Per-level hidden Markov models: a player's state can change within a game.

Each level has a ``K``-state HMM over move tokens (``rank.tokens`` without the phase: 72 symbols),
fitted by Baum-Welch on the role's cached training games with emissions smoothed toward all
levels; a game's log-likelihood is exact (scaled forward algorithm). ``K = 1`` is a plain token
count. ``sides="both"`` adds the opponent's moves with weight ``w``; ``K``, ``alpha``, ``w`` and the
temperatures are chosen on 20% held-out training players.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.bench.scoring import LEVEL_INDEX, LEVELS
from aicup_go.common.moves import game_points
from aicup_go.common.repro import derive_seed
from aicup_go.common.runs import sha256_file
from aicup_go.katago.cache import PositionCache, game_key
from aicup_go.rank.movequality import SIZES as Q_SIZES
from aicup_go.rank.movequality import check_cache_role, latest_cache, own_moves
from aicup_go.rank.tokens import LOSS_EDGES, N_ENT, N_LOSS, N_RANK, RANK_EDGES, T_GRID

V = N_RANK * N_LOSS * N_ENT  # 72 tokens
N_LEVELS = len(LEVELS)
K_GRID = (1, 2, 3, 4)
ALPHA_GRID = (1.0, 10.0)
FLOOR = 1e-300


def move_tokens(arrays: dict[str, np.ndarray], colors: np.ndarray, own: int, thr: np.ndarray,
                skip_first: int) -> np.ndarray:
    """The player's own moves after ``skip_first`` as tokens in [0, V)."""
    m = own_moves(arrays, colors, own, skip_first)
    r = np.digitize(arrays["move_rank"][m["t"]].astype(np.int64), RANK_EDGES)
    loss = np.where(m["balanced"], np.digitize(m["score_loss"], LOSS_EDGES), N_LOSS - 1)
    ent = np.digitize(m["entropy"], thr)
    return ((r * N_LOSS + loss) * N_ENT + ent).astype(np.int64)


def pad(seqs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """``(N, T)`` tokens and mask of the non-empty sequences, padded with token 0."""
    n_t = max((len(s) for s in seqs), default=0)
    obs = np.zeros((len(seqs), max(n_t, 1)), dtype=np.int64)
    mask = np.zeros(obs.shape, dtype=bool)
    for i, s in enumerate(seqs):
        obs[i, :len(s)] = s
        mask[i, :len(s)] = True
    return obs, mask


def forward(obs: np.ndarray, mask: np.ndarray, pi: np.ndarray, a: np.ndarray, b: np.ndarray,
            keep: bool = False):
    """Scaled forward pass: per sequence log-likelihood (and the scaled alphas and scales)."""
    n, n_t = obs.shape
    k = len(pi)
    alpha = np.zeros((n, n_t, k))
    scale = np.ones((n, n_t))
    x = pi[None, :] * b[:, obs[:, 0]].T
    c = np.maximum(x.sum(axis=1), FLOOR)
    alpha[:, 0] = x / c[:, None]
    scale[:, 0] = np.where(mask[:, 0], c, 1.0)
    for t in range(1, n_t):
        x = (alpha[:, t - 1] @ a) * b[:, obs[:, t]].T
        c = np.maximum(x.sum(axis=1), FLOOR)
        m = mask[:, t]
        alpha[:, t] = np.where(m[:, None], x / c[:, None], alpha[:, t - 1])
        scale[:, t] = np.where(m, c, 1.0)
    loglik = np.log(scale).sum(axis=1)
    return (loglik, alpha, scale) if keep else loglik


def baum_welch(seqs: list[np.ndarray], k: int, prior: np.ndarray, alpha_s: float, seed: int,
               iters: int = 40, init: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(pi, A, B)`` of a K-state HMM fitted to the token sequences; the emissions get
    ``alpha_s * prior`` pseudo-counts per state. ``init`` gives the starting model (else random
    emissions around the pooled token distribution and sticky transitions)."""
    seqs = [s for s in seqs if len(s)]
    if not seqs:  # a level with no training game: every state emits the prior
        return np.full(k, 1.0 / k), np.full((k, k), 1.0 / k), np.tile(prior, (k, 1))
    obs, mask = pad(seqs)
    rng = np.random.default_rng(seed)
    counts = np.bincount(np.concatenate(seqs), minlength=V) + alpha_s * prior
    base = counts / counts.sum()
    # random starting emissions around the pooled distribution, never exactly 0 (a 0 makes a
    # one-state model's forward scale vanish and Baum-Welch return NaN)
    b = np.stack([0.9 * rng.dirichlet(base * 200 + 1e-3) + 0.1 * base for _ in range(k)])
    if k == 1:
        b = base[None, :].copy()
    a = np.full((k, k), 0.1 / max(k - 1, 1)) + np.eye(k) * (0.9 - 0.1 / max(k - 1, 1))
    if k == 1:
        a = np.ones((1, 1))
    pi = np.full(k, 1.0 / k)
    if init is not None:
        pi, a, b = (x.copy() for x in init)
    n, n_t = obs.shape
    for _ in range(iters):
        _, alp, scale = forward(obs, mask, pi, a, b, keep=True)
        beta = np.ones((n, n_t, k))
        for t in range(n_t - 2, -1, -1):
            x = (b[:, obs[:, t + 1]].T * beta[:, t + 1]) @ a.T / scale[:, t + 1][:, None]
            beta[:, t] = np.where(mask[:, t + 1][:, None], x, 1.0)
        gamma = alp * beta
        gamma = gamma / np.maximum(gamma.sum(axis=2, keepdims=True), FLOOR)
        gamma *= mask[:, :, None]
        xi = np.zeros((k, k))
        for t in range(n_t - 1):
            m = mask[:, t + 1]
            if not m.any():
                break
            num = (alp[m, t][:, :, None] * a[None] *
                   (b[:, obs[m, t + 1]].T * beta[m, t + 1])[:, None, :]
                   / scale[m, t + 1][:, None, None])
            xi += num.sum(axis=0)
        pi = gamma[np.arange(n), 0].sum(axis=0) + 1e-6
        pi /= pi.sum()
        a = xi + 1e-6
        a /= a.sum(axis=1, keepdims=True)
        em = np.zeros((k, V))
        for s in range(k):
            em[s] = np.bincount(obs[mask], weights=gamma[:, :, s][mask], minlength=V)
        em += alpha_s * prior[None, :]
        b = em / em.sum(axis=1, keepdims=True)
    return pi, a, b


class StateModelRank:
    task = "rank"
    needs_training_data = True

    def __init__(self, layer: str = "dev", role: str = "M_A", runs: str = "runs",
                 net: str = "g170e-b20", skip_first: int = 30,
                 k_grid: tuple[int, ...] | list[int] = K_GRID,
                 alpha_grid: tuple[float, ...] | list[float] = ALPHA_GRID, iters: int = 40,
                 seed: int = 0, holdout: float = 0.2, shuffle_levels: bool = False,
                 sides: str = "own", w_max: float = 4.0, init: str = "random",
                 train_cache: str | None = None, exam_cache: str | None = None) -> None:
        if sides not in ("own", "both") or init not in ("random", "pooled"):
            raise ValueError("sides: own | both; init: random | pooled")
        self.init = init
        self.net, self.skip_first, self.iters = net, skip_first, iters
        self.sides, self.w_max = sides, w_max
        self.w_grid = (tuple(0.25 * i for i in range(round(w_max / 0.25) + 1))
                       if sides == "both" else (0.0,))
        self.k_grid, self.alpha_grid = tuple(k_grid), tuple(alpha_grid)
        self.seed, self.holdout, self.shuffle_levels = seed, holdout, shuffle_levels
        self.train_dir = Path(train_cache) if train_cache else latest_cache(
            runs, f"katago-{net}-train-{role}")
        self.exam_dir = Path(exam_cache) if exam_cache else latest_cache(
            runs, f"katago-{net}-exam-{layer}")
        self.name = "rank-hmm"
        self.fitted: dict[str, object] = {}

    def params(self) -> dict[str, object]:
        return {"net": self.net, "skip_first": self.skip_first, "k_grid": list(self.k_grid),
                "alpha_grid": list(self.alpha_grid), "iters": self.iters, "seed": self.seed,
                "holdout": self.holdout, "shuffle_levels": self.shuffle_levels,
                "sides": self.sides, "w_max": self.w_max, "init": self.init,
                "train_cache": self.train_dir.name,
                "train_cache_sha256": sha256_file(self.train_dir / "positions.npz"),
                "exam_cache": self.exam_dir.name,
                "exam_cache_sha256": sha256_file(self.exam_dir / "positions.npz"),
                "fitted": self.fitted}

    def _tokens(self, cache: PositionCache, sgf: str, color: str,
                opponent: bool = False) -> np.ndarray:
        arrays = cache.game(sgf)
        if arrays is None:
            raise KeyError(f"game {game_key(sgf)} is not in the KataGo cache")
        colors, _ = game_points(sgf)
        own = (0 if color == "B" else 1) ^ int(opponent)
        return move_tokens(arrays, colors, own, self.thr, self.skip_first)

    def _held_out(self, pid: str) -> bool:
        h = hashlib.blake2b(f"hmm|{self.seed}|{pid}".encode(), digest_size=8).digest()
        return int.from_bytes(h, "little") % 1000 < self.holdout * 1000

    def _fit_levels(self, seqs: list[np.ndarray], levels: list[int], k: int, alpha_s: float,
                    prior: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """One model per level; with ``init="pooled"`` every level starts from one model fitted
        to all levels, so the levels' states correspond and their fits start alike."""
        start = (baum_welch(seqs, k, prior, alpha_s, derive_seed(self.seed, "hmm-pooled", k),
                            self.iters) if self.init == "pooled" else None)
        return [baum_welch([s for s, y in zip(seqs, levels) if y == lv], k, prior, alpha_s,
                           derive_seed(self.seed, "hmm", k, lv), self.iters, start)
                for lv in range(N_LEVELS)]

    @staticmethod
    def _game_loglik(models, seqs: list[np.ndarray]) -> np.ndarray:
        """``(games, levels)`` log-likelihoods; an empty game adds nothing."""
        out = np.zeros((len(seqs), N_LEVELS))
        keep = [i for i, s in enumerate(seqs) if len(s)]
        if keep:
            obs, mask = pad([seqs[i] for i in keep])
            for lv, (pi, a, b) in enumerate(models):
                out[keep, lv] = forward(obs, mask, pi, a, b)
        return out

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        z = z - z.max(axis=-1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=-1, keepdims=True)

    def fit(self, corpus, mask) -> None:
        check_cache_role(self.train_dir, mask)
        cache = PositionCache(self.train_dir / "positions.npz")
        rows = [int(r) for r in np.flatnonzero(mask) if game_key(corpus.sgf[r]) in cache.index]
        if len(rows) != len(cache):
            raise ValueError(f"{len(cache) - len(rows)} cached training games are not training "
                             "rows of this model role")
        ent = []
        for r in rows:
            colors, _ = game_points(corpus.sgf[r])
            ent.append(own_moves(cache.game(corpus.sgf[r]), colors,
                                 0 if corpus.color[r] == "B" else 1, self.skip_first)["entropy"])
        self.thr = np.quantile(np.concatenate(ent), [1 / 3, 2 / 3])
        seqs = [self._tokens(cache, corpus.sgf[r], corpus.color[r]) for r in rows]
        both = self.sides == "both"
        opp = ([self._tokens(cache, corpus.sgf[r], corpus.color[r], True) for r in rows]
               if both else None)
        players = [corpus.player_id[r] for r in rows]
        names = sorted(set(players))
        level = {p: LEVEL_INDEX[corpus.level[r]] for p, r in zip(players, rows)}
        if self.shuffle_levels:  # negative control
            perm = np.random.default_rng(self.seed).permutation(len(names))
            level = {p: level[names[j]] for p, j in zip(names, perm)}
        lev = [level[p] for p in players]
        held = np.array([self._held_out(p) for p in players])
        prior = np.bincount(np.concatenate(seqs), minlength=V) + 1.0
        prior = prior / prior.sum()
        by_player: dict[str, list[int]] = {}
        for i, p in enumerate(players):
            if held[i]:
                by_player.setdefault(p, []).append(i)
        sims = {}
        for k in Q_SIZES:
            groups, ys = [], []
            for p in sorted(by_player):
                idx = by_player[p]
                order = np.random.default_rng(derive_seed(self.seed, "hmm-q", k, p)).permutation(
                    len(idx))
                for g in range(len(idx) // k):
                    groups.append([idx[j] for j in order[g * k:(g + 1) * k]])
                    ys.append(level[p])
            sims[k] = (groups, np.array(ys, dtype=np.int64))
        held_idx = np.flatnonzero(held)
        table, best = {}, {"held_nll": np.inf}
        for k in self.k_grid:
            for alpha_s in self.alpha_grid:
                models = self._fit_levels([s for s, h in zip(seqs, held) if not h],
                                          [y for y, h in zip(lev, held) if not h], k, alpha_s,
                                          prior)
                gl = dict(zip(held_idx, self._game_loglik(models, [seqs[i] for i in held_idx])))
                go = (dict(zip(held_idx, self._game_loglik(models, [opp[i] for i in held_idx])))
                      if both else None)
                n = sum(len(v[1]) for v in sims.values())
                for w in self.w_grid:
                    nll_total, temps = 0.0, {}
                    for size, (groups, ys) in sims.items():
                        if not len(ys):
                            continue
                        ll = np.array([sum(gl[i] + (w * go[i] if both else 0.0) for i in g)
                                       for g in groups])
                        nlls = [-np.log(self._softmax(ll / t)[np.arange(len(ys)), ys]
                                        + 1e-12).mean() for t in T_GRID]
                        j = int(np.argmin(nlls))
                        temps[size] = float(T_GRID[j])
                        nll_total += nlls[j] * len(ys)
                    key = f"K{k}/a{alpha_s:g}" + (f"/w{w:g}" if both else "")
                    table[key] = round(nll_total / n, 5)
                    if nll_total / n < best["held_nll"]:
                        best = {"K": k, "alpha": alpha_s, "w": w, "T": temps,
                                "held_nll": nll_total / n}
        self.models = self._fit_levels(seqs, lev, best["K"], best["alpha"], prior)
        self.fitted = {**best, "held_out_nll": table, "games": len(rows)}

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], np.ndarray]]:
        if not hasattr(self, "_exam"):
            self._exam = PositionCache(self.exam_dir / "positions.npz")
        temps, w = self.fitted["T"], self.fitted.get("w", 0.0)
        out = {}
        for pool, qs in inp.questions.items():
            games = [(s, c) for q in qs for s, c in zip(q.sgfs, q.colors)]
            gl = self._game_loglik(self.models, [self._tokens(self._exam, s, c) for s, c in games])
            if self.sides == "both":
                gl = gl + w * self._game_loglik(
                    self.models, [self._tokens(self._exam, s, c, True) for s, c in games])
            bounds = np.cumsum([0] + [len(q.sgfs) for q in qs])
            probs = []
            for i, q in enumerate(qs):
                size = min(temps, key=lambda s: (abs(s - len(q.sgfs)), s))
                probs.append(self._softmax(gl[bounds[i]:bounds[i + 1]].sum(axis=0) / temps[size]))
            out[pool] = ([q.question_id for q in qs], np.array(probs))
        return out
