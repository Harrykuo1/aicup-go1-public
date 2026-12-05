"""Per-level counting model for `rank`: how players of each level answer local shapes.

As in language identification with one n-gram model per language: the state is the 3x3 / 5x5
window around the opponent's previous move plus the move-number bucket (``common.local``), the
action the move's offset from that stone; P_L(a | mid) backs off to P_L(a | coarse) and to all
levels. A question sums log P_L over its own moves, scaled by a temperature fitted on held-out
training players.
"""

from __future__ import annotations

import hashlib

import numpy as np

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.bench.scoring import LEVEL_INDEX, LEVELS
from aicup_go.common.counts import CountTable
from aicup_go.common.local import local_features
from aicup_go.common.moves import ORIENTATIONS, REL_CODES

N_LEVELS = len(LEVELS)
SIZES = (5, 10, 15, 20)
T_GRID = 10 ** np.linspace(-1, 3, 81)


def _states(f: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bucket = f["bucket"].astype(np.int64)
    return f["coarse"] * 16 + bucket, f["mid"] * 16 + bucket, f["offset"].astype(np.int64)


class LevelCountRank:
    task = "rank"
    needs_training_data = True

    def __init__(self, beta: float = 10.0, gamma: float = 10.0, skip_first: int = 0,
                 orient: str = "raw", max_games_per_level: int | None = 20_000,
                 holdout: float = 0.1, shuffle_levels: bool = False, seed: int = 0) -> None:
        if orient not in ORIENTATIONS:
            raise ValueError(f"orient must be one of {ORIENTATIONS}")
        self.beta, self.gamma = float(beta), float(gamma)
        self.skip_first = skip_first
        self.orient = orient
        self.max_games_per_level = max_games_per_level
        self.holdout = holdout
        self.shuffle_levels = shuffle_levels
        self.seed = seed
        self.temperature: float | None = None
        self.tables = None
        self.name = "rb-count"

    def params(self) -> dict[str, object]:
        return {"beta": self.beta, "gamma": self.gamma, "skip_first": self.skip_first,
                "orient": self.orient, "max_games_per_level": self.max_games_per_level,
                "holdout": self.holdout, "shuffle_levels": self.shuffle_levels,
                "seed": self.seed, "temperature": self.temperature}

    # ---- training ---------------------------------------------------------------------

    def _rows(self, corpus, mask) -> np.ndarray:
        rows = np.flatnonzero(mask)
        if self.max_games_per_level is None:
            return rows
        rng = np.random.default_rng(self.seed)
        level = np.array([LEVEL_INDEX[corpus.level[r]] for r in rows])
        keep = []
        for lv in range(N_LEVELS):
            r = rows[level == lv]
            if len(r) > self.max_games_per_level:
                r = np.sort(rng.choice(r, self.max_games_per_level, replace=False))
            keep.append(r)
        return np.sort(np.concatenate(keep))

    def _held_out(self, pid: str) -> bool:
        h = hashlib.blake2b(f"{self.seed}|{pid}".encode(), digest_size=8).digest()
        return int.from_bytes(h, "little") % 1000 < self.holdout * 1000

    def fit(self, corpus, mask) -> None:
        rows = self._rows(corpus, mask)
        pids = [corpus.player_id[r] for r in rows]
        level = np.array([LEVEL_INDEX[corpus.level[r]] for r in rows])
        if self.shuffle_levels:  # negative control: give every player a random other level
            players = sorted(set(pids))
            own = {p: LEVEL_INDEX[corpus.level[r]] for p, r in zip(pids, rows)}
            perm = np.random.default_rng(self.seed).permutation(len(players))
            new = {p: own[players[j]] for p, j in zip(players, perm)}
            level = np.array([new[p] for p in pids])
        f = local_features([(corpus.sgf[r], corpus.color[r]) for r in rows], self.orient,
                           self.skip_first)
        move_level = level[f["game"]]
        held = np.array([self._held_out(p) for p in pids])
        move_held = held[f["game"]]
        self.tables = self._count(f, move_level, ~move_held)
        self.temperature = self._fit_temperature(f, rows, pids, level, held, corpus)
        self.tables = self._count(f, move_level, np.ones(len(move_level), dtype=bool))

    def _count(self, f, move_level, use) -> dict[str, object]:
        """Count tables of the moves in ``use``. States are renumbered through a vocabulary
        (raw 5x5 codes are too large to combine with actions and levels in 64 bits); states
        never seen here get the id ``len(vocab)`` and are never counted."""
        sc, sm, a = (x[use] for x in _states(f))
        lv = move_level[use]
        vc, vm = np.unique(sc), np.unique(sm)
        ic, im = np.searchsorted(vc, sc), np.searchsorted(vm, sm)
        return {
            "vocab_c": vc, "vocab_m": vm,
            "c_ctx": CountTable.build(ic, lv, N_LEVELS),
            "c_key": CountTable.build(ic * REL_CODES + a, lv, N_LEVELS),
            "m_ctx": CountTable.build(im, lv, N_LEVELS),
            "m_key": CountTable.build(im * REL_CODES + a, lv, N_LEVELS),
        }

    @staticmethod
    def _ids(vocab: np.ndarray, states: np.ndarray) -> np.ndarray:
        i = np.searchsorted(vocab, states)
        hit = i < len(vocab)
        hit[hit] = vocab[i[hit]] == states[hit]
        return np.where(hit, i, len(vocab))

    def _fit_temperature(self, f, rows, pids, level, held, corpus) -> float:
        """T minimising the log loss of simulated questions from held-out players."""
        rng = np.random.default_rng(self.seed + 1)
        groups: dict[tuple[str, str], list[int]] = {}
        for g, (p, r) in enumerate(zip(pids, rows)):
            if held[g]:
                groups.setdefault((p, corpus.color[r]), []).append(g)
        q_games, q_owner, truth = [], [], []
        for key in sorted(groups):
            games = groups[key]
            for n in SIZES:
                if len(games) >= n:
                    q_games += list(rng.choice(games, n, replace=False))
                    q_owner += [len(truth)] * n
                    truth.append(level[games[0]])
        if not truth:
            return 1.0
        # a game can be drawn for several questions of its player; each question adds up the
        # per-game log-likelihoods of its own draw
        ll = np.zeros((len(truth), N_LEVELS))
        per_game = self._game_loglik(f, len(rows))
        np.add.at(ll, np.array(q_owner), per_game[np.array(q_games)])
        truth = np.array(truth)
        z = ll - ll.max(axis=1, keepdims=True)
        losses = []
        for t in T_GRID:
            zt = z / t
            logp = zt - np.log(np.exp(zt).sum(axis=1, keepdims=True))
            losses.append(-logp[np.arange(len(truth)), truth].mean())
        return float(T_GRID[int(np.argmin(losses))])

    # ---- scoring ----------------------------------------------------------------------

    def _move_loglik(self, f) -> np.ndarray:
        """(moves x levels) log P_L(action | mid state), with

            P_all(a | coarse) = (N(coarse, a) + gamma / A) / (N(coarse) + gamma)
            P_L(a | coarse)   = (n_L(coarse, a) + beta * P_all) / (n_L(coarse) + beta)
            P_L(a | mid)      = (n_L(mid, a) + beta * P_L(a | coarse)) / (n_L(mid) + beta)
        """
        sc, sm, a = _states(f)
        t = self.tables
        ic, im = self._ids(t["vocab_c"], sc), self._ids(t["vocab_m"], sm)
        nc_ctx, tot_c_ctx = t["c_ctx"].lookup(ic)
        nc_key, tot_c_key = t["c_key"].lookup(ic * REL_CODES + a)
        nm_ctx, _ = t["m_ctx"].lookup(im)
        nm_key, _ = t["m_key"].lookup(im * REL_CODES + a)
        p_all = (tot_c_key + self.gamma / REL_CODES) / (tot_c_ctx + self.gamma)
        p_c = (nc_key + self.beta * p_all[:, None]) / (nc_ctx + self.beta)
        p_m = (nm_key + self.beta * p_c) / (nm_ctx + self.beta)
        return np.log(p_m)

    def _game_loglik(self, f, n_games: int) -> np.ndarray:
        """(games x levels) summed log-likelihood per game (games without moves get 0)."""
        out = np.zeros((n_games, N_LEVELS))
        step = 200_000
        for lo in range(0, len(f["game"]), step):
            sl = {k: v[lo:lo + step] for k, v in f.items()}
            np.add.at(out, sl["game"], self._move_loglik(sl))
        return out

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], np.ndarray]]:
        """Per pool: question ids and (questions x 10) level probabilities."""
        out = {}
        for pool, qs in inp.questions.items():
            games = [(s, c) for q in qs for s, c in zip(q.sgfs, q.colors)]
            owner = np.repeat(np.arange(len(qs)), [len(q.sgfs) for q in qs])
            f = local_features(games, self.orient, self.skip_first)
            ll = np.zeros((len(qs), N_LEVELS))
            np.add.at(ll, owner, self._game_loglik(f, len(games)))
            z = (ll - ll.max(axis=1, keepdims=True)) / self.temperature
            p = np.exp(z)
            out[pool] = ([q.question_id for q in qs], p / p.sum(axis=1, keepdims=True))
        return out
