"""Named corner events of a player's opening, and a bag-of-events identification method.

The first 60 plies become named events (``OPEN``, ``APPR`` / ``INV``, ``ENCL``, ``RESP``; ``SIDE``,
``CF``, ``C3`` outside the default view) read in each corner's own frame ``(p, q)``, so they do not
depend on the board's rotation or the exact move number. ``EventBagPlayer`` scores a question by
the summed log-likelihood ratio of its events, each candidate's event distribution (Dirichlet
weight ``alpha`` toward the pool) against the pool's.
"""

from __future__ import annotations

import hashlib

import numpy as np

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.common.moves import NPTS, game_points

SIZE = 19
MAX_PLY = 60
ZONE_LINES = 7
XS = tuple(pt % SIZE for pt in range(NPTS))
YS = tuple(pt // SIZE for pt in range(NPTS))
LINE = tuple(min(x, 18 - x, y, 18 - y) + 1 for x, y in zip(XS, YS))


def _frame(c: int, x: int, y: int) -> tuple[int, int]:
    """``(p, q)`` of point ``(x, y)`` seen from corner ``c`` (0 top left, 1 top right, 2 bottom
    right, 3 bottom left)."""
    if c == 0:
        return y + 1, x + 1
    if c == 1:
        return 19 - x, y + 1
    if c == 2:
        return 19 - y, 19 - x
    return x + 1, 19 - y


def _zone(x: int, y: int) -> int:
    """The corner zone of a point, or -1 outside the four corners."""
    if ZONE_LINES <= x <= 18 - ZONE_LINES or ZONE_LINES <= y <= 18 - ZONE_LINES:
        return -1
    top, left = y < 9, x < 9
    return 0 if (top and left) else 1 if top else 3 if left else 2


FRAME = tuple(tuple(_frame(c, XS[pt], YS[pt]) for pt in range(NPTS)) for c in range(4))
ZONE = tuple(_zone(XS[pt], YS[pt]) for pt in range(NPTS))
NEAR4 = tuple(tuple(q for q in range(NPTS) if q != pt and abs(XS[q] - XS[pt]) <= 4
                    and abs(YS[q] - YS[pt]) <= 4) for pt in range(NPTS))
REL_OF = {(1, 0): "contact", (1, 1): "diag", (2, 0): "jump1", (2, 1): "knight", (3, 0): "jump2",
          (3, 1): "bigknight"}

PT_CHIRAL = ("44", "33", "55", "34a", "34b", "35a", "35b", "45a", "45b", "oth")
PT_PLAIN = ("44", "33", "55", "34", "35", "45", "oth")
RELS = ("contact", "diag", "jump1", "knight", "jump2", "bigknight", "far")
HEIGHTS = ("low", "high")
RESP_KINDS = (("attach-under", "attach-top", "attach-side", "touch-diag")
              + tuple(f"pincer{k}{h}" for k in (1, 2, 3, 4) for h in HEIGHTS)
              + tuple(f"own-{r}" for r in RELS[:-1]) + ("local-other", "tenuki"))
SIDE_LINES = ("12", "3", "4", "5+")
SIDE_CTX = ("none", "own", "opp", "both")
F1_FAMILIES = ("OPEN", "APPR", "INV", "ENCL", "RESP")


def build_vocab() -> list[str]:
    toks = [f"OPEN:{t}" for t in PT_CHIRAL]
    toks += ["APPR:33"] + [f"APPR:{t}:{r}:{h}" for t in PT_PLAIN for r in RELS for h in HEIGHTS]
    toks += ["INV:33"] + [f"INV:{r}:{h}" for r in RELS for h in HEIGHTS]
    toks += [f"ENCL:{t}:{r}:{h}" for t in PT_PLAIN for r in RELS for h in HEIGHTS]
    toks += [f"RESP:{k}" for k in RESP_KINDS]
    toks += [f"SIDE:{a}:{b}" for a in SIDE_LINES for b in SIDE_CTX]
    toks += [f"CF:{r}:{h}" for r in (*RELS, "away") for h in HEIGHTS]
    toks += [f"C3:{r}:{h}" for r in RELS for h in HEIGHTS]
    return toks


VOCAB = build_vocab()
TOK = {t: i for i, t in enumerate(VOCAB)}
V = len(VOCAB)
FAMILY = np.array([t.split(":")[0] for t in VOCAB])
F1_MASK = np.isin(FAMILY, F1_FAMILIES)
VIEWS = ("f1", "all")


def _ptype(p: int, q: int, chiral: bool) -> str:
    a, b = (p, q) if p <= q else (q, p)
    if a == b:
        return {3: "33", 4: "44", 5: "55"}.get(a, "oth")
    if (a, b) in ((3, 4), (3, 5), (4, 5)):
        return f"{a}{b}" + (("a" if p < q else "b") if chiral else "")
    return "oth"


def _rel(a: int, b: int) -> str:
    dx, dy = abs(XS[a] - XS[b]), abs(YS[a] - YS[b])
    return REL_OF.get((dx, dy) if dx >= dy else (dy, dx), "far")


def _nearest(stones: list[int], pt: int) -> int:
    """The stone closest to ``pt`` (Chebyshev distance); the earliest one on ties."""
    x, y = XS[pt], YS[pt]
    best, bd = stones[0], 99
    for s in stones:
        d = max(abs(XS[s] - x), abs(YS[s] - y))
        if d < bd:
            best, bd = s, d
    return best


def _response(pt: int, c: int, apt: int, mine: list[int]) -> tuple[str, bool]:
    """Own reply ``pt`` to the enemy approach ``apt`` in corner ``c``: (event, is it local)."""
    dx, dy = abs(XS[pt] - XS[apt]), abs(YS[pt] - YS[apt])
    if dx + dy == 1:
        la, lm = LINE[apt], LINE[pt]
        kind = "attach-under" if lm < la else "attach-top" if lm > la else "attach-side"
        return f"RESP:{kind}", True
    if dx == 1 and dy == 1:
        return "RESP:touch-diag", True
    pa, qa = FRAME[c][apt]
    pm, qm = FRAME[c][pt]
    if pa != qa and min(pa, qa) <= 4:  # the approach stands along one edge: pincers lie beyond
        along_a, along_m, height = (pa, pm, qm) if qa < pa else (qa, qm, pm)
        k = along_m - along_a
        if 2 <= k <= 5 and height in (3, 4):
            return f"RESP:pincer{k - 1}{'low' if height == 3 else 'high'}", True
    r = _rel(_nearest(mine, apt), pt)
    if r != "far":
        return f"RESP:own-{r}", True
    if max(dx, dy) <= 4 or ZONE[pt] == c:
        return "RESP:local-other", True
    return "RESP:tenuki", False


def _move_event(pt: int, c: int, zown, zopp, board: bytearray, last_opp: int) -> str:
    if c < 0:
        line = LINE[pt]
        lb = "12" if line <= 2 else "3" if line == 3 else "4" if line == 4 else "5+"
        o = any(board[q] == 1 for q in NEAR4[pt])
        t = any(board[q] == 2 for q in NEAR4[pt])
        return f"SIDE:{lb}:{'both' if o and t else 'own' if o else 'opp' if t else 'none'}"
    mine, theirs = zown[c], zopp[c]
    p, q = FRAME[c][pt]
    h = "low" if LINE[pt] <= 3 else "high"
    if not mine and not theirs:
        return f"OPEN:{_ptype(p, q, True)}"
    if not mine:
        kind = "APPR" if len(theirs) == 1 else "INV"
        if (p, q) == (3, 3):
            return f"{kind}:33"
        a = _nearest(theirs, pt)
        if kind == "APPR":
            pa, qa = FRAME[c][a]
            return f"APPR:{_ptype(pa, qa, False)}:{_rel(a, pt)}:{h}"
        return f"INV:{_rel(a, pt)}:{h}"
    if not theirs:
        if len(mine) == 1:
            s = mine[0]
            ps, qs = FRAME[c][s]
            return f"ENCL:{_ptype(ps, qs, False)}:{_rel(s, pt)}:{h}"
        return f"C3:{_rel(_nearest(mine, pt), pt)}:{h}"
    near = last_opp >= 0 and max(abs(XS[last_opp] - XS[pt]), abs(YS[last_opp] - YS[pt])) <= 3
    return f"CF:{_rel(last_opp, pt) if near else 'away'}:{h}"


def extract_events(colors, points, own: int, max_ply: int = MAX_PLY) -> list[tuple[int, str]]:
    """Events of player ``own`` (0 black, 1 white) in the first ``max_ply`` plies: a list of
    ``(ply, event)`` in order.

    Corner zones are lines 1-7 from both edges, each with its own frame ``(p, q)`` (``q`` from the
    edge leading into the corner, ``p`` from the edge leading out, walking clockwise); a mirror
    only swaps ``p`` and ``q``. ``OPEN``: own first stone in an empty corner; ``APPR`` / ``INV``:
    own first stone in a corner held by one / more enemy stones; ``ENCL``: own second stone in a
    corner the enemy has not entered; ``RESP``: own reply right after the enemy entered a corner
    the player holds. Captures are ignored."""
    n = min(len(points), max_ply)
    board = bytearray(NPTS)  # 1 own, 2 enemy; captures are ignored
    zown: tuple[list[int], ...] = ([], [], [], [])
    zopp: tuple[list[int], ...] = ([], [], [], [])
    pending = None  # (corner, point) of an enemy approach the next own move answers
    last_opp = -1
    out = []
    for i in range(n):
        pt = int(points[i])
        if pt >= NPTS:  # a pass (none in this data)
            pending = None
            continue
        c = ZONE[pt]
        if colors[i] != own:
            pending = (c, pt) if c >= 0 and not zopp[c] and zown[c] else None
            if c >= 0:
                zopp[c].append(pt)
            board[pt] = 2
            last_opp = pt
            continue
        local = False
        if pending is not None:
            tok, local = _response(pt, pending[0], pending[1], zown[pending[0]])
            out.append((i, tok))
            pending = None
        if not local:
            out.append((i, _move_event(pt, c, zown, zopp, board, last_opp)))
        if c >= 0:
            zown[c].append(pt)
        board[pt] = 1
    return out


def game_event_ids(sgf: str, color: str, view: str = "f1") -> np.ndarray:
    """Event ids (indices into ``VOCAB``) of the player of ``color`` in one game."""
    colors, points = game_points(sgf)
    ids = np.array([TOK[t] for _, t in extract_events(colors, points, 0 if color == "B" else 1)],
                   dtype=np.int64)
    return ids[F1_MASK[ids]] if view == "f1" else ids


class EventBagPlayer:
    task = "player"

    def __init__(self, view: str = "f1", alpha: float = 20.0,
                 shuffle_refs: bool = False) -> None:
        if view not in VIEWS:
            raise ValueError(f"view must be one of {VIEWS}")
        self.view = view
        self.alpha = float(alpha)
        self.shuffle_refs = shuffle_refs
        self.name = "events"
        self._cache: dict[bytes, np.ndarray] = {}

    def params(self) -> dict[str, object]:
        return {"view": self.view, "alpha": self.alpha, "shuffle_refs": self.shuffle_refs}

    def fit(self, corpus, mask) -> None:  # nothing is trained
        return None

    def _events(self, sgf: str, color: str) -> np.ndarray:
        key = hashlib.blake2b(sgf.encode(), digest_size=16).digest() + color.encode()
        if key not in self._cache:
            self._cache[key] = game_event_ids(sgf, color, self.view)
        return self._cache[key]

    def _counts(self, games: list[tuple[str, str]], owner: np.ndarray, n: int) -> np.ndarray:
        out = np.zeros((n, V))
        for (sgf, color), o in zip(games, owner):
            ids = self._events(sgf, color)
            if len(ids):
                np.add.at(out[o], ids, 1.0)
        return out

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], list[str], np.ndarray]]:
        """Per pool: candidate ids, question ids, and a (questions x candidates) score matrix."""
        out = {}
        for pool, games in inp.candidates.items():
            cands = sorted({g.player_id for g in games})
            col = {c: i for i, c in enumerate(cands)}
            owner = np.array([col[g.player_id] for g in games])
            if self.shuffle_refs:  # negative control: break the link between games and people
                owner = np.random.default_rng(0).permutation(owner)
            ref = self._counts([(g.sgf, g.color) for g in games], owner, len(cands))
            tot = ref.sum(axis=0)
            p_pool = 0.99 * tot / max(tot.sum(), 1.0) + 0.01 / V
            p_cand = (ref + self.alpha * p_pool) / (ref.sum(axis=1, keepdims=True) + self.alpha)
            weight = np.log(p_cand) - np.log(p_pool)  # (candidates x events)
            qs = inp.questions[pool]
            q_owner = np.arange(len(qs))
            q_games = [(s, c) for q in qs for s, c in zip(q.sgfs, q.colors)]
            q_counts = self._counts(q_games, np.repeat(q_owner, [len(q.sgfs) for q in qs]),
                                    len(qs))
            out[pool] = (cands, [q.question_id for q in qs], q_counts @ weight.T)
        return out
