"""Checks an upload file against the official rules before it is uploaded.

A submission is invalid if any question is missing, so every problem is reported rather than
stopping at the first one. An empty list means valid.
"""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from aicup_go.bench.scoring import LEVELS
from aicup_go.submit.formats import (
    PLAYER_SUBMISSION_COLUMNS,
    RANK_SUBMISSION_COLUMNS,
    FormatError,
    Question,
    player_pool,
    question_pool,
    read_player_submission,
    read_rank_submission,
)


def _check_ids(ids: Sequence[str], questions: Sequence[Question]) -> list[str]:
    errors = []
    expected = [q.question_id for q in questions]
    counts = Counter(ids)
    duplicated = sorted(q for q, n in counts.items() if n > 1)
    missing = sorted(set(expected) - counts.keys())
    extra = sorted(counts.keys() - set(expected))
    if duplicated:
        errors.append(f"{len(duplicated)} duplicated question ids, e.g. {duplicated[:3]}")
    if missing:
        errors.append(f"{len(missing)} missing question ids, e.g. {missing[:3]}")
    if extra:
        errors.append(f"{len(extra)} unknown question ids, e.g. {extra[:3]}")
    if len(ids) != len(expected):
        errors.append(f"{len(ids)} rows, expected {len(expected)}")
    if not errors and list(ids) != expected:
        # Rows must follow the test files' question order.
        first = next(i for i, (a, b) in enumerate(zip(ids, expected)) if a != b)
        errors.append(f"rows are not in the test files' question order (first at row {first + 2})")
    return errors


def _check_fields(path: str | Path, n_columns: int) -> list[str]:
    """Every line must have exactly the header's number of fields."""
    bad = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for line, row in enumerate(csv.reader(f), start=1):
            if len(row) != n_columns:
                bad.append(line)
    return [f"{len(bad)} lines with a wrong number of fields, e.g. line {bad[0]}"] if bad else []


def validate_player_submission(path: str | Path, questions: Sequence[Question],
                               pools: Mapping[str, set[str]]) -> list[str]:
    """``pools`` maps ``"pub"``/``"priv"`` to the candidate player ids of that pool;
    ``questions`` are in the test files' order (pub file, then priv file)."""
    try:
        rows = read_player_submission(path)
    except FormatError as exc:
        return [str(exc)]
    errors = _check_fields(path, len(PLAYER_SUBMISSION_COLUMNS))
    errors += _check_ids([qid for qid, _ in rows], questions)
    for qid, top in rows:
        if any(not p for p in top):
            errors.append(f"{qid}: empty prediction")
            continue
        if len(set(top)) != len(top):
            errors.append(f"{qid}: repeated players in top-5")
        try:
            pool = question_pool(qid)
        except FormatError as exc:
            errors.append(str(exc))
            continue
        for player in top:
            try:
                wrong_pool = player_pool(player) != pool
            except FormatError:
                wrong_pool = False
            if wrong_pool:
                errors.append(f"{qid}: {player} belongs to the other pool")
            elif player not in pools.get(pool, set()):
                errors.append(f"{qid}: {player} is not a candidate of pool {pool}")
    return errors


def validate_rank_submission(path: str | Path, questions: Sequence[Question]) -> list[str]:
    try:
        rows = read_rank_submission(path)
    except FormatError as exc:
        return [str(exc)]
    errors = _check_fields(path, len(RANK_SUBMISSION_COLUMNS))
    errors += _check_ids([qid for qid, _ in rows], questions)
    for qid, pred in rows:
        if pred not in LEVELS:
            errors.append(f"{qid}: invalid level {pred!r}")
    return errors
