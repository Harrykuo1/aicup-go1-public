"""Interaction and rhythm fingerprints of a player, and a cheap order test.

Every own move becomes tokens from one replay, using only distances and Go-rule facts (so they
do not change under the board's symmetries): ``I`` (what the opponent's move did x how the player
answered x distance), ``R`` (distances to both previous moves x towards centre / edge), ``T``
(return to an area), ``E`` (game ending) and ``O`` (ordered pairs of move types, off by default).
``RhythmPlayer`` scores like ``EventBagPlayer``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from multiprocessing import Pool

import numpy as np

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.common.board import BLACK, EMPTY, WHITE, Board, IllegalMoveError, neighbors
from aicup_go.common.moves import PASS, game_points

SIZE = 19
FAMILIES = ("I", "R", "T", "E", "O")
DEFAULT_FAMILIES = ("I", "R", "T", "E")
NBRS = neighbors(SIZE)
ORDER_GAPS = (2, 3, 4, 5)
EFFECTS = ("none", "cap", "atari", "two", "contact", "near", "far")
ANSWERS = ("capture", "save", "atari", "contact", "quiet")
DISTS = ("1", "2", "3", "5", "9", "-")
MOVES = ("-", "in", "same", "out")
RETURNS = ("1", "2", "3", "6", "11", "never")
LENGTHS = tuple(str(50 * i) for i in range(7))
COARSE = tuple(f"{a}{n}" for a in ANSWERS for n in "nf")


def build_vocab() -> list[str]:
    """Every token the families can make, in a fixed order (ids are positions)."""
    return ([f"I:{e}:{a}:{d}" for e in EFFECTS for a in ANSWERS for d in DISTS]
            + [f"R:{d}:{e}:{m}" for d in DISTS for e in DISTS for m in MOVES]
            + [f"T:{r}:{n}" for r in RETURNS for n in "nf"]
            + [f"E:{w}:{n}" for w in ("own", "opp") for n in LENGTHS]
            + [f"O:{a}>{b}" for a in COARSE for b in COARSE])


VOCAB = build_vocab()
TOK = {t: i for i, t in enumerate(VOCAB)}
V = len(VOCAB)


def dist(a: int, b: int) -> int:
    ya, xa = divmod(a, SIZE)
    yb, xb = divmod(b, SIZE)
    return max(abs(ya - yb), abs(xa - xb))


def dbucket(d: int | None) -> str:
    if d is None:
        return "-"
    return "1" if d <= 1 else "2" if d == 2 else "3" if d <= 4 else "5" if d <= 8 else "9"


def line(p: int) -> int:
    y, x = divmod(p, SIZE)
    return min(x, SIZE - 1 - x, y, SIZE - 1 - y) + 1


def return_bucket(gap: int | None) -> str:
    if gap is None:
        return "never"
    return "1" if gap <= 1 else "2" if gap == 2 else "3" if gap <= 5 else "6" if gap <= 10 \
        else "11"


def length_bucket(n: int) -> str:
    return str(min(n // 50, 6) * 50)


def _near(board: Board, p: int, code: int, radius: int = 2) -> bool:
    y, x = divmod(p, SIZE)
    for yy in range(max(0, y - radius), min(SIZE, y + radius + 1)):
        for xx in range(max(0, x - radius), min(SIZE, x + radius + 1)):
            if board.stones[yy * SIZE + xx] == code:
                return True
    return False


def _min_libs(board: Board, p: int, code: int) -> int | None:
    """The fewest liberties among the groups of ``code`` next to ``p`` (None if there is none)."""
    best = None
    for q in NBRS[p]:
        if board.stones[q] == code:
            n = len(board.group(q)[1])
            best = n if best is None else min(best, n)
    return best


def move_tokens(sgf: str, color: str) -> tuple[list[tuple[int, str, str, str, str]], str]:
    """Per own move (not a pass), in order: ``(ply, I, R, T, coarse)``, where ``coarse`` is the
    move's type for the order pairs; and the game's ``E`` token. One replay; a move on an
    occupied point ends the game early.

    ``I``: what the opponent's previous move did to the player (captured, atari or two liberties
    on an adjacent group, contact, within two lines, none) x how the player answered (captured,
    saved, atari, contact, quiet) x the distance. ``R``: the distances to the player's and the
    opponent's previous moves x towards the centre, along the line or towards the edge. ``T``:
    own moves since the player last played within two lines, and whether the opponent's move was
    near too. ``E``: who played the last move x the game's length. Distances are Chebyshev, in
    buckets 1, 2, 3-4, 5-8, 9+."""
    colors, points = game_points(sgf)
    own = 0 if color == "B" else 1
    own_code, opp_code = (BLACK, WHITE) if own == 0 else (WHITE, BLACK)
    board = Board(SIZE)
    out: list[tuple[int, str, str, str, str]] = []
    history: list[int] = []  # own moves played so far
    last_own = last_opp = None
    effect = "none"  # what the opponent's last move did to the player
    for t in range(len(points)):
        c, p = int(colors[t]), int(points[t])
        if c != own:
            if p == PASS:
                last_opp, effect = None, "none"
                board.play(BLACK if c == 0 else WHITE, None)
                continue
            try:
                res = board.play(opp_code, p)
            except IllegalMoveError:
                break
            libs = _min_libs(board, p, own_code)
            effect = ("cap" if res.captured else "atari" if libs == 1 else "two" if libs == 2
                      else "contact" if libs is not None
                      else "near" if _near(board, p, own_code) else "far")
            last_opp = p
            continue
        if p == PASS:
            board.play(own_code, None)
            continue
        if board.stones[p] != EMPTY:
            break
        save = _min_libs(board, p, own_code) == 1
        res = board.play(own_code, p)
        enemy = _min_libs(board, p, opp_code)
        resp = ("capture" if res.captured else "save" if save else "atari" if enemy == 1
                else "contact" if enemy is not None else "quiet")
        d_opp = dist(p, last_opp) if last_opp is not None else None
        d_own = dist(p, last_own) if last_own is not None else None
        move = ("-" if last_own is None else "in" if line(p) > line(last_own)
                else "same" if line(p) == line(last_own) else "out")
        gap = next((len(history) - k for k in range(len(history) - 1, -1, -1)
                    if dist(p, history[k]) <= 2), None)
        near_opp = "n" if d_opp is not None and d_opp <= 2 else "f"
        out.append((t, f"I:{effect}:{resp}:{dbucket(d_opp)}",
                    f"R:{dbucket(d_own)}:{dbucket(d_opp)}:{move}",
                    f"T:{return_bucket(gap)}:{near_opp}", f"{resp}{near_opp}"))
        history.append(p)
        last_own = p
    end = (f"E:{'own' if int(colors[-1]) == own else 'opp'}:{length_bucket(len(points))}"
           if len(points) else "")
    return out, end


def game_tokens(sgf: str, color: str, families: Sequence[str] = DEFAULT_FAMILIES,
                min_ply: int = 0, shuffle_order: bool = False) -> list[str]:
    """The tokens of the player of ``color`` in one game."""
    fam = set(families)
    moves, end = move_tokens(sgf, color)
    tokens: list[str] = []
    coarse: list[str] = []
    for t, i_tok, r_tok, t_tok, kind in moves:
        if t < min_ply:
            continue
        if "I" in fam:
            tokens.append(i_tok)
        if "R" in fam:
            tokens.append(r_tok)
        if "T" in fam:
            tokens.append(t_tok)
        coarse.append(kind)
    if "E" in fam and end:
        tokens.append(end)
    if "O" in fam:
        if shuffle_order and coarse:
            seed = int.from_bytes(hashlib.blake2b(sgf.encode(), digest_size=8).digest(), "little")
            coarse = [coarse[i] for i in np.random.default_rng(seed).permutation(len(coarse))]
        for i, a in enumerate(coarse):
            for g in ORDER_GAPS:
                if i + g < len(coarse):
                    tokens.append(f"O:{a}>{coarse[i + g]}")
    return tokens


def tokens_job(job: tuple) -> np.ndarray:
    """``game_tokens`` as vocabulary ids (int16), for ``Pool.map``."""
    sgf, color, families, min_ply, shuffle_order = job
    return np.array([TOK[t] for t in game_tokens(sgf, color, families, min_ply, shuffle_order)],
                    dtype=np.int16)


class RhythmPlayer:
    """Bench method ``rhythm``."""

    task = "player"

    def __init__(self, families: Sequence[str] = DEFAULT_FAMILIES, min_ply: int = 0,
                 alpha: float = 20.0, shuffle_order: bool = False, shuffle_refs: bool = False,
                 processes: int = 8) -> None:
        bad = set(families) - set(FAMILIES)
        if bad:
            raise ValueError(f"unknown token families {sorted(bad)}; choose from {FAMILIES}")
        self.families, self.min_ply, self.alpha = tuple(families), int(min_ply), float(alpha)
        self.shuffle_order, self.shuffle_refs = bool(shuffle_order), bool(shuffle_refs)
        self.processes = int(processes)
        self.name = "rhythm"
        self._cache: dict[bytes, np.ndarray] = {}

    def params(self) -> dict[str, object]:
        return {"families": list(self.families), "min_ply": self.min_ply, "alpha": self.alpha,
                "shuffle_order": self.shuffle_order, "shuffle_refs": self.shuffle_refs}

    def fit(self, corpus, mask) -> None:  # nothing is trained
        return None

    @staticmethod
    def _key(sgf: str, color: str) -> bytes:
        return hashlib.blake2b(sgf.encode(), digest_size=16).digest() + color.encode()

    def _fill(self, games: list[tuple[str, str]]) -> None:
        todo = sorted({(s, c) for s, c in games if self._key(s, c) not in self._cache})
        jobs = [(s, c, self.families, self.min_ply, self.shuffle_order) for s, c in todo]
        if self.processes > 1 and len(jobs) > 64:
            with Pool(self.processes) as pool:
                out = pool.map(tokens_job, jobs, chunksize=64)
        else:
            out = [tokens_job(j) for j in jobs]
        for (s, c), toks in zip(todo, out):
            self._cache[self._key(s, c)] = toks

    def _counts(self, games: list[tuple[str, str]], owner: np.ndarray, n: int) -> np.ndarray:
        out = np.zeros((n, V))
        for (sgf, color), o in zip(games, owner):
            ids = self._cache[self._key(sgf, color)]
            if len(ids):
                np.add.at(out[o], ids.astype(np.int64), 1.0)
        return out

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], list[str], np.ndarray]]:
        out = {}
        for pool, games in inp.candidates.items():
            qs = inp.questions[pool]
            ref_games = [(g.sgf, g.color) for g in games]
            q_games = [(s, c) for q in qs for s, c in zip(q.sgfs, q.colors)]
            self._fill(ref_games + q_games)
            cands = sorted({g.player_id for g in games})
            col = {c: i for i, c in enumerate(cands)}
            owner = np.array([col[g.player_id] for g in games])
            if self.shuffle_refs:  # negative control: break the link between games and people
                owner = np.random.default_rng(0).permutation(owner)
            ref = self._counts(ref_games, owner, len(cands))
            tot = ref.sum(axis=0)
            p_pool = 0.99 * tot / max(tot.sum(), 1.0) + 0.01 / V
            p_cand = (ref + self.alpha * p_pool) / (ref.sum(axis=1, keepdims=True) + self.alpha)
            weight = np.log(p_cand) - np.log(p_pool)
            q_counts = self._counts(q_games, np.repeat(np.arange(len(qs)),
                                                       [len(q.sgfs) for q in qs]), len(qs))
            out[pool] = (cands, [q.question_id for q in qs], q_counts @ weight.T)
        return out
