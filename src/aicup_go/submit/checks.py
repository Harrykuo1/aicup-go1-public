"""Checks on the official test files before anything is predicted; each returns a list of
problems (empty: fine), so ``submit.make`` can report all at once.

``pool_problems``: every id carries its file's pool (pub_ / priv_). ``structure_problems``: the
official shape (per pool 400 questions, 100 each of 5 / 10 / 15 / 20 games, 400 black candidates
with 100 games each; ``shape="v2"``: 1 / 2 / 3 / 5 games, 600 candidates with 10 games each).
``reading_problems``: records the fast reading and the full parser read differently.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence

from aicup_go.common.moves import readings_differ
from aicup_go.submit.formats import (
    POOLS,
    CandidateGame,
    FormatError,
    Question,
    player_pool,
    question_pool,
)

HD_PROP = re.compile(r"(?<![A-Z])HD\[")  # as submit.canon
QUESTIONS_PER_POOL = 400
GAMES_PER_SIZE = {5: 100, 10: 100, 15: 100, 20: 100}
CANDIDATES_PER_POOL, GAMES_PER_CANDIDATE = 400, 100
# player shapes: questions per number of games, candidates, games per candidate, black only
SHAPES = {
    "v1": (GAMES_PER_SIZE, CANDIDATES_PER_POOL, GAMES_PER_CANDIDATE, True),
    "v2": ({1: 100, 2: 100, 3: 100, 5: 100}, 600, 10, False),
}


def pool_problems(questions: Mapping[str, Sequence[Question]],
                  candidates: Mapping[str, Sequence[CandidateGame]]) -> list[str]:
    out = []
    for pool in POOLS:
        for kind, ids, which in (
                ("question", [q.question_id for q in questions.get(pool, [])], question_pool),
                ("candidate", [g.player_id for g in candidates.get(pool, [])], player_pool)):
            wrong = []
            for i in ids:
                try:
                    if which(i) != pool:
                        wrong.append(i)
                except FormatError:
                    wrong.append(i)
            if wrong:
                out.append(f"{pool}: {len(wrong)} {kind} ids of another pool or none, e.g. "
                           f"{wrong[:2]} (public and private files swapped?)")
    return out


def structure_problems(task: str, questions: Mapping[str, Sequence[Question]],
                       candidates: Mapping[str, Sequence[CandidateGame]],
                       shape: str = "v1") -> list[str]:
    if shape not in SHAPES or (shape != "v1" and task != "player"):
        raise ValueError(f"shape {shape!r} for task {task!r}")
    per_size, n_candidates, n_games, black_only = SHAPES[shape]
    out = []
    for pool in POOLS:
        qs = questions.get(pool, [])
        if len(qs) != QUESTIONS_PER_POOL:
            out.append(f"{pool}: {len(qs)} questions, expected {QUESTIONS_PER_POOL}")
        ids = Counter(q.question_id for q in qs)
        if len(ids) != len(qs):
            out.append(f"{pool}: repeated question ids")
        sizes = dict(sorted(Counter(len(q.sgfs) for q in qs).items()))
        if sizes != per_size:
            out.append(f"{pool}: questions per number of games {sizes}, expected {per_size}")
        if task == "rank":
            mixed = [q.question_id for q in qs if len(set(q.colors)) != 1]
            if mixed:
                out.append(f"{pool}: {len(mixed)} rank questions with both colours, e.g. "
                           f"{mixed[:2]}")
            continue
        not_black = [q.question_id for q in qs if set(q.colors) != {"B"}]
        if black_only and not_black:
            out.append(f"{pool}: {len(not_black)} player questions not all black, e.g. "
                       f"{not_black[:2]}")
        gs = candidates.get(pool, [])
        per = Counter(g.player_id for g in gs)
        if len(per) != n_candidates or set(per.values()) != {n_games}:
            out.append(f"{pool}: {len(per)} candidates with {sorted(set(per.values()))} games "
                       f"each, expected {n_candidates} x {n_games}")
        if len({g.game_id for g in gs}) != len(gs):
            out.append(f"{pool}: repeated candidate game ids")
        if black_only and any(g.color != "B" for g in gs):
            out.append(f"{pool}: {sum(g.color != 'B' for g in gs)} candidate games not black")
    return out


def hd_problems(questions: Mapping[str, Sequence[Question]],
                candidates: Mapping[str, Sequence[CandidateGame]]) -> list[str]:
    """Records that still hold ``HD[n]``: members choose games by a hash of the record's text,
    so ``submit.canon`` takes the property out of the test files first."""
    out = []
    for pool in POOLS:
        sgfs = [s for q in questions.get(pool, []) for s in q.sgfs]
        sgfs += [g.sgf for g in candidates.get(pool, [])]
        n = sum(bool(HD_PROP.search(s)) for s in sgfs)
        if n:
            out.append(f"{pool}: {n} records hold HD[n]; run submit.canon on the test files first")
    return out


def reading_problems(questions: Mapping[str, Sequence[Question]],
                     candidates: Mapping[str, Sequence[CandidateGame]]) -> list[str]:
    out = []
    for pool in POOLS:
        for kind, sgfs in (("question", [s for q in questions.get(pool, []) for s in q.sgfs]),
                           ("candidate", [g.sgf for g in candidates.get(pool, [])])):
            bad = [d for d in map(readings_differ, sgfs) if d]
            if bad:
                out.append(f"{pool}: {len(bad)} {kind} records read differently by the two "
                           f"readers, e.g. {bad[0]}")
    return out
