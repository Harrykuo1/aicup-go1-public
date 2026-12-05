"""Moves as tokens, counted per level (`rank`).

Each level gets a token distribution from the role's training games, smoothed toward all levels
(``a``); a question's log-likelihood per level over a per-size temperature gives the level
probabilities. Sources: ``"katago"`` (policy rank x score loss x entropy tertile x phase per move,
from ``katago.cache``; ``order=1`` adds same-side pairs) and ``"shapes"`` (``common.shapes``).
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
from aicup_go.common.shapes import TYPES, shape_table
from aicup_go.katago.cache import PositionCache, game_key
from aicup_go.rank.movequality import PHASES, latest_cache, own_moves
from aicup_go.rank.movequality import SIZES as Q_SIZES

SOURCES = ("katago", "shapes")
RANK_EDGES = np.array([1, 3, 10])  # policy rank: top | 2-3 | 4-10 | worse
LOSS_EDGES = np.array([0.5, 2.0, 5.0, 10.0])  # score loss in balanced positions
N_RANK, N_LOSS, N_ENT, N_PHASE = 4, 6, 3, 3  # loss bin 5: an unbalanced position
SIDE_SPAN = N_RANK * N_LOSS * N_ENT * N_PHASE  # 216 tokens per side
PH_EDGES = np.array([p[0] for p in PHASES[1:]])
A_GRID = (1.0, 10.0, 100.0, 1e3, 1e4, 1e5)
T_GRID = np.exp(np.linspace(np.log(0.02), np.log(100.0), 86))
N_LEVELS = len(LEVELS)


def katago_tokens(arrays: dict[str, np.ndarray], colors: np.ndarray, own: int,
                  thr: np.ndarray, skip_first: int, sides: str, order: int) -> np.ndarray:
    """The tokens of one game (unigrams, then same-side pairs when ``order`` is 1)."""
    out = []
    for s, who in enumerate((own, 1 - own)):
        if s and sides == "own":
            break
        m = own_moves(arrays, colors, who, skip_first)
        t = m["t"]
        r = np.digitize(arrays["move_rank"][t].astype(np.int64), RANK_EDGES)
        loss = np.where(m["balanced"], np.digitize(m["score_loss"], LOSS_EDGES), N_LOSS - 1)
        ent = np.digitize(m["entropy"], thr)
        ph = np.searchsorted(PH_EDGES, t, side="right")
        tok = (((r * N_LOSS + loss) * N_ENT + ent) * N_PHASE + ph + s * SIDE_SPAN).astype(np.int64)
        out.append(tok)
        if order >= 1 and len(tok) > 1:
            out.append(2 * SIDE_SPAN + tok[:-1] * (2 * SIDE_SPAN) + tok[1:])
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


class LevelTokenRank:
    task = "rank"
    needs_training_data = True

    def __init__(self, source: str = "katago", layer: str = "dev", role: str = "M_A",
                 runs: str = "runs", net: str = "g170e-b20", sides: str = "both",
                 order: int = 0, skip_first: int = 30,
                 shapes: tuple[str, ...] | list[str] = ("k3", "k5", "opp3", "opp5"),
                 players_per_level: int = 300, games_per_player: int = 20, seed: int = 0,
                 holdout: float = 0.2, shuffle_levels: bool = False,
                 train_cache: str | None = None, exam_cache: str | None = None,
                 processes: int | None = None) -> None:
        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}")
        if sides not in ("own", "both") or order not in (0, 1):
            raise ValueError("sides: own | both; order: 0 | 1")
        if any(t not in TYPES for t in shapes):
            raise ValueError(f"shapes must be among {TYPES}")
        self.source, self.sides, self.order, self.skip_first = source, sides, order, skip_first
        self.shapes = tuple(shapes)
        self.players_per_level, self.games_per_player = players_per_level, games_per_player
        self.seed, self.holdout, self.shuffle_levels = seed, holdout, shuffle_levels
        self.net, self.processes = net, processes
        self.name = "rank-tokens"
        if source == "katago":
            self.train_dir = Path(train_cache) if train_cache else latest_cache(
                runs, f"katago-{net}-train-{role}")
            self.exam_dir = Path(exam_cache) if exam_cache else latest_cache(
                runs, f"katago-{net}-exam-{layer}")
        self.fitted: dict[str, object] = {}

    def params(self) -> dict[str, object]:
        out: dict[str, object] = {
            "source": self.source, "sides": self.sides, "order": self.order,
            "skip_first": self.skip_first, "shapes": list(self.shapes),
            "players_per_level": self.players_per_level,
            "games_per_player": self.games_per_player, "seed": self.seed,
            "holdout": self.holdout, "shuffle_levels": self.shuffle_levels,
            "fitted": {k: v for k, v in self.fitted.items() if k in ("a", "T", "held_nll",
                                                                    "vocab", "games")}}
        if self.source == "katago":
            out.update({"train_cache": self.train_dir.name,
                        "train_cache_sha256": sha256_file(self.train_dir / "positions.npz"),
                        "exam_cache": self.exam_dir.name,
                        "exam_cache_sha256": sha256_file(self.exam_dir / "positions.npz")})
        return out

    # ---- tokens ----------------------------------------------------------------------------

    def _katago(self, cache: PositionCache, sgf: str, color: str) -> np.ndarray:
        arrays = cache.game(sgf)
        if arrays is None:
            raise KeyError(f"game {game_key(sgf)} is not in the KataGo cache")
        colors, _ = game_points(sgf)
        return katago_tokens(arrays, colors, 0 if color == "B" else 1, self.thr,
                             self.skip_first, self.sides, self.order)

    def _shape_tokens(self, games: list[tuple[str, str]]) -> list[np.ndarray]:
        tab = shape_table(games, processes=self.processes)
        keep = tab["ply"] >= self.skip_first
        game = tab["game"][keep]
        bounds = np.searchsorted(game, np.arange(len(games) + 1))
        cols = [tab[t][keep] for t in self.shapes]
        return [np.concatenate([c[bounds[i]:bounds[i + 1]] for c in cols])
                for i in range(len(games))]

    # ---- counting --------------------------------------------------------------------------

    @staticmethod
    def _counts(tokens: list[np.ndarray], levels: list[int]) -> dict[str, np.ndarray]:
        lens = np.array([len(t) for t in tokens])
        allt = np.concatenate(tokens) if tokens else np.zeros(0, dtype=np.int64)
        lev = np.repeat(np.asarray(levels, dtype=np.int64), lens)
        vocab, inv = np.unique(allt, return_inverse=True)
        counts = np.zeros((N_LEVELS, len(vocab)))
        np.add.at(counts, (lev, inv), 1.0)
        total = counts.sum(axis=0)
        return {"vocab": vocab, "counts": counts, "p": total / max(total.sum(), 1.0),
                "n_level": counts.sum(axis=1)}

    @staticmethod
    def _loglik(model: dict[str, np.ndarray], tokens: np.ndarray, a: float) -> np.ndarray:
        """Log-likelihood of the tokens under each level (unseen tokens dropped)."""
        vocab = model["vocab"]
        if not len(vocab) or not len(tokens):
            return np.zeros(N_LEVELS)
        idx = np.minimum(np.searchsorted(vocab, tokens), len(vocab) - 1)
        idx = idx[vocab[idx] == tokens]
        ut, mult = np.unique(idx, return_counts=True)
        num = np.log(model["counts"][:, ut] + a * model["p"][ut]) @ mult
        return num - len(idx) * np.log(model["n_level"] + a)

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        z = z - z.max(axis=-1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=-1, keepdims=True)

    # ---- training --------------------------------------------------------------------------

    def _held_out(self, pid: str) -> bool:
        h = hashlib.blake2b(f"tok|{self.seed}|{pid}".encode(), digest_size=8).digest()
        return int.from_bytes(h, "little") % 1000 < self.holdout * 1000

    def _training_rows(self, corpus, mask) -> list[int]:
        if self.source == "katago":
            cache = PositionCache(self.train_dir / "positions.npz")
            rows = [int(r) for r in np.flatnonzero(mask)
                    if game_key(corpus.sgf[r]) in cache.index]
            if len(rows) != len(cache):
                raise ValueError(f"{len(cache) - len(rows)} cached training games are not "
                                 "training rows of this model role")
            self._train_cache = cache
            return rows
        by_level: dict[int, dict[str, list[int]]] = {i: {} for i in range(N_LEVELS)}
        for r in np.flatnonzero(mask):
            by_level[LEVEL_INDEX[corpus.level[r]]].setdefault(corpus.player_id[r], []).append(
                int(r))
        rows = []
        for lv, players in by_level.items():
            rng = np.random.default_rng(derive_seed(self.seed, "rank-tokens", lv))
            names = sorted(players)
            pick = rng.choice(len(names), size=min(self.players_per_level, len(names)),
                              replace=False)
            for j in sorted(pick):
                rs = players[names[j]]
                take = rng.choice(len(rs), size=min(self.games_per_player, len(rs)),
                                  replace=False)
                rows += [rs[k] for k in sorted(take)]
        return rows

    def fit(self, corpus, mask) -> None:
        rows = self._training_rows(corpus, mask)
        if self.source == "katago":
            cache = self._train_cache
            ent = []
            for r in rows:
                arrays = cache.game(corpus.sgf[r])
                colors, _ = game_points(corpus.sgf[r])
                m = own_moves(arrays, colors, 0 if corpus.color[r] == "B" else 1,
                              self.skip_first)
                ent.append(m["entropy"])
            self.thr = np.quantile(np.concatenate(ent), [1 / 3, 2 / 3])
            tokens = [self._katago(cache, corpus.sgf[r], corpus.color[r]) for r in rows]
        else:
            tokens = self._shape_tokens([(corpus.sgf[r], corpus.color[r]) for r in rows])
        players = [corpus.player_id[r] for r in rows]
        names = sorted(set(players))
        level = {p: LEVEL_INDEX[corpus.level[r]] for p, r in zip(players, rows)}
        if self.shuffle_levels:  # negative control: every player gets another player's level
            perm = np.random.default_rng(self.seed).permutation(len(names))
            level = {p: level[names[j]] for p, j in zip(names, perm)}
        lev = [level[p] for p in players]
        held = np.array([self._held_out(p) for p in players])
        fit_model = self._counts([t for t, h in zip(tokens, held) if not h],
                                 [y for y, h in zip(lev, held) if not h])
        by_player: dict[str, list[int]] = {}
        for i, p in enumerate(players):
            if held[i]:
                by_player.setdefault(p, []).append(i)
        best: dict[str, object] = {"held_nll": np.inf}
        sims = {}
        for k in Q_SIZES:
            qs, ys = [], []
            for p in sorted(by_player):
                idx = by_player[p]
                order = np.random.default_rng(derive_seed(self.seed, "tok-q", k, p)).permutation(
                    len(idx))
                for g in range(len(idx) // k):
                    qs.append(np.concatenate([tokens[idx[j]] for j in order[g * k:(g + 1) * k]]))
                    ys.append(level[p])
            sims[k] = (qs, np.array(ys, dtype=np.int64))
        for a in A_GRID:
            nll_total, temps = 0.0, {}
            for k, (qs, ys) in sims.items():
                if not len(ys):
                    continue
                ll = np.array([self._loglik(fit_model, q, a) for q in qs])
                nlls = [-np.log(self._softmax(ll / t)[np.arange(len(ys)), ys] + 1e-12).mean()
                        for t in T_GRID]
                j = int(np.argmin(nlls))
                temps[k] = float(T_GRID[j])
                nll_total += nlls[j] * len(ys)
            n = sum(len(v[1]) for v in sims.values())
            if n and nll_total / n < best["held_nll"]:
                best = {"a": a, "T": temps, "held_nll": nll_total / n}
        if "a" not in best:
            raise ValueError("no held-out questions to choose the smoothing and temperature")
        self.model = self._counts(tokens, lev)
        self.fitted = {**best, "vocab": len(self.model["vocab"]), "games": len(rows)}

    # ---- prediction ------------------------------------------------------------------------

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], np.ndarray]]:
        """Per pool: question ids and (questions x 10) level probabilities."""
        if self.source == "katago" and not hasattr(self, "_exam"):
            self._exam = PositionCache(self.exam_dir / "positions.npz")
        a, temps = self.fitted["a"], self.fitted["T"]
        out = {}
        for pool, qs in inp.questions.items():
            games = [(s, c) for q in qs for s, c in zip(q.sgfs, q.colors)]
            if self.source == "katago":
                toks = [self._katago(self._exam, s, c) for s, c in games]
            else:
                toks = self._shape_tokens(games)  # one batch per pool
            bounds = np.cumsum([0] + [len(q.sgfs) for q in qs])
            probs = []
            for i, q in enumerate(qs):
                ll = self._loglik(self.model, np.concatenate(toks[bounds[i]:bounds[i + 1]]), a)
                k = min(temps, key=lambda s: (abs(s - len(q.sgfs)), s))
                probs.append(self._softmax(ll / temps[k]))
            out[pool] = ([q.question_id for q in qs], np.array(probs))
        return out
