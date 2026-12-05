"""bench-v1.1 `player` variants applied at scoring time, on the v1.0 questions and candidates.

The runner transforms what a method sees: rotated or mirrored games, fewer games per question,
or games turned to their usual orientation (see ``VARIANTS``); the generated families ``v2``,
``v2ctl`` and ``dose`` come from ``aicup_go.bench.build_v2``. Methods must never import this
module (``tests/test_variants.py`` checks the imports).
"""

from __future__ import annotations

import hashlib
import re
from functools import cache
from pathlib import Path

import numpy as np

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.common.moves import game_points
from aicup_go.common.orientation import Habit, turn_sgf, usual_symmetry
from aicup_go.common.symmetry import apply_symmetry
from aicup_go.submit.formats import CandidateGame, Question

RULE_VERSION = 1
# - v1-rotate: every game gets one of the 8 symmetries (a keyed hash of its SGF text);
#   v1-mirror-query: every query game mirrored left to right, candidates unchanged.
# - v3-k5 / -k3 / -k2 / -k1: every question keeps k of its games in keyed-hash order (each shorter
#   question inside the longer ones); v2-k3 / v2-k1: the same on v2; v3-k1-d2 / -d3 / -d4: only
#   the 2nd, 3rd or 4th game in that order, so one person's one-game draws never share a game.
# - v1-rotate-query / v2-rotate-query: every query game turned by one of the 7 symmetries other
#   than the identity, candidates unchanged.
# - v1-usual, v3-k5-usual, v3-k1-usual, v2-usual: every game turned to its usual orientation, as
#   submit.turnback's games mode does; *-usual-query: only the query games. They read M_A's habit
#   (USUAL_HABIT), so they are for the dev layer only.
DRAWS = ("v3-k1-d2", "v3-k1-d3", "v3-k1-d4")
RUNTIME = ("v1-rotate", "v1-mirror-query", "v3-k5", "v3-k3", "v3-k2", "v3-k1", *DRAWS)
GENERATED = ("v2", "v2ctl", "dose")
COMPOSED = {"v2-k3": "v2", "v2-k1": "v2"}  # a generated family, shortened like v3-k
# variant -> (the variant first applied, then what is turned)
TURNED = {"v1-rotate-query": ("standard", "rotate-query"),
          "v2-rotate-query": ("v2", "rotate-query"), "v1-usual": ("standard", "usual"), "v3-k5-usual": ("v3-k5", "usual"),
          "v3-k1-usual": ("v3-k1", "usual"), "v2-usual": ("v2", "usual"),
          "v1-usual-query": ("standard", "usual-query"), "v2-usual-query": ("v2", "usual-query")}
VARIANTS = ("standard", *RUNTIME, *GENERATED, *COMPOSED, *TURNED)
# M_A's habit (the dev layer's training role)
USUAL_HABIT = "runs/20261015-074154_rank_habit-M_A-p4/habit.npz"
USUAL_HABIT_SHA256 = "65af21bd9562a5f3457815dd1d746b7c3649a943ebee1447f0e33f0f1dff7134"
_KEY = b"aicup-go/bench-v1.1/"
_MOVE = re.compile(r"([;\s])([BW])\[([a-t]{2})?\]")
_PROP = re.compile(r"(?:^|[;(\s\]])([A-Z]{1,2})\[")
ALLOWED_PROPS = {"SZ", "B", "W"}
MIRROR = 1  # left to right: column a <-> s, rows unchanged


def keyed_hash(rule: str, text: str) -> bytes:
    """A hash only this module computes: the key names the variant and its rule version."""
    key = (_KEY + f"{rule}/{RULE_VERSION}".encode())[:64]
    return hashlib.blake2b(text.encode(), key=key, digest_size=16).digest()


def family(variant: str) -> str:
    """The bench-v1.1 episode family a variant reads; "" for the v1.0 episodes."""
    if variant in TURNED:
        return family(TURNED[variant][0])
    return variant if variant in GENERATED else COMPOSED.get(variant, "")


def usual_variant(variant: str) -> bool:
    """Whether the variant reads M_A's habit (dev layer only)."""
    return variant in TURNED and TURNED[variant][1] != "rotate-query"


@cache
def usual_habit() -> Habit:
    data = Path(USUAL_HABIT).read_bytes()
    if hashlib.sha256(data).hexdigest() != USUAL_HABIT_SHA256:
        raise SystemExit(f"{USUAL_HABIT} is not the pinned M_A habit (SHA-256 differs)")
    return Habit.load(USUAL_HABIT)


def rotation_of(sgf: str) -> int:
    return keyed_hash("v1-rotate", sgf)[0] % 8


def query_rotation_of(sgf: str) -> int:
    """One of the 7 symmetries other than the identity (``v1-rotate-query``)."""
    return 1 + keyed_hash("v1-rotate-query", sgf)[0] % 7


def to_usual(sgf: str, habit: Habit) -> str:
    """The game turned to its usual orientation, as ``submit.turnback``'s ``games`` mode."""
    return turn_sgf(sgf, usual_symmetry(game_points(sgf)[1], habit))


def rotate_sgf(sgf: str, s: int) -> str:
    """The same game under board symmetry ``s``; passes stay passes. Only ``SZ``, ``B`` and
    ``W`` properties are supported (the training data has nothing else)."""
    props = set(_PROP.findall(sgf))
    if props - ALLOWED_PROPS:
        raise ValueError(f"cannot rotate SGF with properties {sorted(props - ALLOWED_PROPS)}")
    if s == 0:
        return sgf

    def sub(m: re.Match) -> str:
        xy = m.group(3)
        if not xy or xy == "tt":
            return m.group(0)
        p = (ord(xy[1]) - 97) * 19 + ord(xy[0]) - 97
        q = int(apply_symmetry(np.array(p), s))
        return f"{m.group(1)}{m.group(2)}[{chr(97 + q % 19)}{chr(97 + q // 19)}]"

    return _MOVE.sub(sub, sgf)


def hash_order(q: Question) -> list[int]:
    return sorted(range(len(q.sgfs)), key=lambda i: keyed_hash("v3-short", q.sgfs[i]))


def draw(q: Question, d: int) -> Question:
    """The ``d``-th game of a question in keyed-hash order as a one-game question (``d = 1`` is
    ``shorten(q, 1)``)."""
    if len(q.sgfs) < d:
        raise ValueError(f"{q.question_id} has {len(q.sgfs)} games, fewer than draw {d}")
    i = hash_order(q)[d - 1]
    return Question(q.question_id, (q.sgfs[i],), (q.colors[i],))


def shorten(q: Question, k: int) -> Question:
    """Keep ``k`` games of a question, ranked by their keyed hash (unchanged when it has at most
    ``k`` games)."""
    if len(q.sgfs) <= k:
        return q
    order = hash_order(q)[:k]
    return Question(q.question_id, tuple(q.sgfs[i] for i in order),
                    tuple(q.colors[i] for i in order))


def turn_games(inp: EpisodeInput, turn, candidates: bool) -> EpisodeInput:
    """Every query game, and the candidate games when ``candidates``, through ``turn``."""
    questions = {pool: [Question(q.question_id, tuple(turn(s) for s in q.sgfs), q.colors)
                        for q in qs] for pool, qs in inp.questions.items()}
    if not candidates:
        return EpisodeInput(questions, inp.candidates)
    return EpisodeInput(questions, {pool: [CandidateGame(g.game_id, g.player_id, turn(g.sgf),
                                                         g.color) for g in games]
                                    for pool, games in inp.candidates.items()})


def apply_variant(inp: EpisodeInput, variant: str, habit: Habit | None = None) -> EpisodeInput:
    """What a method sees under a scoring-time variant (``standard`` returns ``inp``). ``habit``
    replaces M_A's for the ``usual`` variants (tests only)."""
    if variant in ("standard", *GENERATED):
        return inp
    if variant in TURNED:
        first, what = TURNED[variant]
        inp = apply_variant(inp, first)
        if what == "rotate-query":
            return turn_games(inp, lambda s: rotate_sgf(s, query_rotation_of(s)), False)
        h = habit or usual_habit()
        return turn_games(inp, lambda s: to_usual(s, h), what == "usual")
    if variant == "v1-rotate":
        def turn(sgf: str) -> str:
            return rotate_sgf(sgf, rotation_of(sgf))
        questions = {pool: [Question(q.question_id, tuple(turn(s) for s in q.sgfs), q.colors)
                            for q in qs] for pool, qs in inp.questions.items()}
        candidates = {pool: [CandidateGame(g.game_id, g.player_id, turn(g.sgf), g.color)
                             for g in games] for pool, games in inp.candidates.items()}
        return EpisodeInput(questions, candidates)
    if variant == "v1-mirror-query":
        questions = {pool: [Question(q.question_id, tuple(rotate_sgf(s, MIRROR) for s in q.sgfs),
                                     q.colors) for q in qs] for pool, qs in inp.questions.items()}
        return EpisodeInput(questions, inp.candidates)
    if variant in DRAWS:
        d = int(variant.rsplit("-d", 1)[1])
        return EpisodeInput({pool: [draw(q, d) for q in qs]
                             for pool, qs in inp.questions.items()}, inp.candidates)
    if variant.startswith("v3-k") or variant in COMPOSED:
        k = int(variant.rsplit("-k", 1)[1])
        return EpisodeInput({pool: [shorten(q, k) for q in qs]
                             for pool, qs in inp.questions.items()}, inp.candidates)
    raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")


def describe(variant: str) -> dict[str, object]:
    """Variant name and rule, bound into a run's input fingerprint; the ``usual`` variants also
    bind the habit's SHA-256."""
    if usual_variant(variant):
        return {"name": variant, "rule_version": RULE_VERSION, "habit_sha256": USUAL_HABIT_SHA256}
    return {"name": variant, "rule_version": RULE_VERSION}
