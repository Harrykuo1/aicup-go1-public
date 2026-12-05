"""Readers and writers for the official CSV files.

Local benchmark files use exactly the same schema and id prefixes, so one inference path reads
both.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

MAX_GAMES = 20
TOP_K = 5
QUESTION_COLUMNS = (
    ["question_id", "num_games"]
    + [f"sgf_{i}" for i in range(1, MAX_GAMES + 1)]
    + [f"color_{i}" for i in range(1, MAX_GAMES + 1)]
)
CANDIDATE_COLUMNS = ["game_id", "player_id", "sgf_content", "color"]
TRAINING_COLUMNS = ["player_id", "game_id", "rank", "color", "sgf_content"]
PLAYER_SUBMISSION_COLUMNS = ["question_id"] + [f"top_{i}" for i in range(1, TOP_K + 1)]
RANK_SUBMISSION_COLUMNS = ["question_id", "pred_rank"]
POOLS = ("pub", "priv")


class FormatError(ValueError):
    """A file does not follow the official schema."""


@dataclass(frozen=True)
class Question:
    question_id: str
    sgfs: tuple[str, ...]
    colors: tuple[str, ...]


@dataclass(frozen=True)
class CandidateGame:
    game_id: str
    player_id: str
    sgf: str
    color: str


@dataclass(frozen=True)
class TrainingGame:
    player_id: str
    game_id: str
    rank: str
    color: str
    sgf: str


def question_pool(question_id: str) -> str:
    """``"pub"`` or ``"priv"`` from a question id such as ``pub_q_0001``."""
    for pool in POOLS:
        if question_id.startswith(pool + "_"):
            return pool
    raise FormatError(f"question id {question_id!r} has no pub_/priv_ prefix")


def player_pool(player_id: str) -> str:
    """``"pub"`` or ``"priv"`` from a candidate id such as ``pub_p_ab12``."""
    for pool in POOLS:
        if player_id.startswith(pool + "_p_"):
            return pool
    raise FormatError(f"player id {player_id!r} has no pub_p_/priv_p_ prefix")


def _reader(path: Path, columns: Sequence[str], exact: bool) -> Iterator[dict[str, str]]:
    """Rows as dicts. Strict: column names unique, every row exactly the
    header's number of fields (a short or long row would otherwise shift or drop values)."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        repeated = sorted({c for c in header if header.count(c) > 1})
        if repeated:
            raise FormatError(f"{path}: repeated column names {repeated}")
        if exact and header != list(columns):
            raise FormatError(f"{path}: header {header!r} != {list(columns)!r}")
        missing = [c for c in columns if c not in header]
        if missing:
            raise FormatError(f"{path}: missing columns {missing}")
        for row in reader:
            if not row:
                continue  # a blank line, as csv.DictReader
            if len(row) != len(header):
                raise FormatError(f"{path}:{reader.line_num}: {len(row)} fields, the header has "
                                  f"{len(header)}")
            yield dict(zip(header, row))


def _writer(path: Path, columns: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def read_questions(path: str | Path) -> list[Question]:
    questions = []
    for line, row in enumerate(_reader(Path(path), QUESTION_COLUMNS, exact=False), start=2):
        qid = row["question_id"]
        if not qid:
            raise FormatError(f"{path}:{line}: empty question_id")
        try:
            n = int(row["num_games"])
        except ValueError as exc:
            raise FormatError(f"{path}:{line}: bad num_games {row['num_games']!r}") from exc
        if not 1 <= n <= MAX_GAMES:
            raise FormatError(f"{path}:{line}: num_games {n} out of range")
        sgfs = tuple(row[f"sgf_{i}"] for i in range(1, n + 1))
        colors = tuple(row[f"color_{i}"] for i in range(1, n + 1))
        if not all(sgfs) or any(row[f"sgf_{i}"] for i in range(n + 1, MAX_GAMES + 1)):
            raise FormatError(f"{path}:{line}: sgf columns do not match num_games={n}")
        if any(c not in ("B", "W") for c in colors):
            raise FormatError(f"{path}:{line}: bad colors {colors!r}")
        questions.append(Question(qid, sgfs, colors))
    return questions


def write_questions(path: str | Path, questions: Iterable[Question]) -> None:
    def rows():
        for q in questions:
            n = len(q.sgfs)
            if not 1 <= n <= MAX_GAMES or len(q.colors) != n:
                raise FormatError(f"question {q.question_id}: {n} games, {len(q.colors)} colors")
            pad = [""] * (MAX_GAMES - n)
            yield [q.question_id, n, *q.sgfs, *pad, *q.colors, *pad]

    _writer(Path(path), QUESTION_COLUMNS, rows())


def read_candidates(path: str | Path) -> list[CandidateGame]:
    """Checked like ``read_questions``: no empty field, and a colour must be exactly ``B`` or
    ``W``."""
    games = []
    for line, r in enumerate(_reader(Path(path), CANDIDATE_COLUMNS, exact=False), start=2):
        if not all(r[c] for c in CANDIDATE_COLUMNS):
            raise FormatError(f"{path}:{line}: an empty field")
        if r["color"] not in ("B", "W"):
            raise FormatError(f"{path}:{line}: bad color {r['color']!r}")
        games.append(CandidateGame(r["game_id"], r["player_id"], r["sgf_content"], r["color"]))
    return games


def write_candidates(path: str | Path, games: Iterable[CandidateGame]) -> None:
    _writer(Path(path), CANDIDATE_COLUMNS,
            ([g.game_id, g.player_id, g.sgf, g.color] for g in games))


def iter_training(path: str | Path) -> Iterator[TrainingGame]:
    for r in _reader(Path(path), TRAINING_COLUMNS, exact=False):
        yield TrainingGame(r["player_id"], r["game_id"], r["rank"], r["color"], r["sgf_content"])


def write_player_submission(path: str | Path, preds: Mapping[str, Sequence[str]],
                            order: Sequence[str]) -> None:
    """Write ``question_id, top_1..top_5`` rows in ``order`` (the test files' question order)."""
    def rows():
        for qid in order:
            top = list(preds[qid])
            if len(top) != TOP_K:
                raise FormatError(f"question {qid}: {len(top)} predictions")
            yield [qid, *top]

    _writer(Path(path), PLAYER_SUBMISSION_COLUMNS, rows())


def write_rank_submission(path: str | Path, preds: Mapping[str, str],
                          order: Sequence[str]) -> None:
    _writer(Path(path), RANK_SUBMISSION_COLUMNS, ([qid, preds[qid]] for qid in order))


def read_player_submission(path: str | Path) -> list[tuple[str, tuple[str, ...]]]:
    """Rows in file order; duplicates are kept so the validator can report them."""
    return [
        (r["question_id"], tuple(r[f"top_{i}"] for i in range(1, TOP_K + 1)))
        for r in _reader(Path(path), PLAYER_SUBMISSION_COLUMNS, exact=True)
    ]


def read_rank_submission(path: str | Path) -> list[tuple[str, str]]:
    return [(r["question_id"], r["pred_rank"])
            for r in _reader(Path(path), RANK_SUBMISSION_COLUMNS, exact=True)]
