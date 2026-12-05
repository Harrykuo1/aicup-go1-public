"""Score predictions on bench episodes.

Methods only read the official-format files of one episode (``load_episode``); answers are read
here, by the scorer. Predictions come in as an upload file so the same validator guards both the
bench and real uploads.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from aicup_go.bench.layout import answers_file, candidates_file, player_test_file, rank_test_file
from aicup_go.bench.scoring import player_question_score, rank_question_score
from aicup_go.bench.split import POOLS
from aicup_go.submit.formats import (
    CandidateGame,
    Question,
    read_candidates,
    read_player_submission,
    read_questions,
    read_rank_submission,
)
from aicup_go.submit.validate import validate_player_submission, validate_rank_submission

TASKS = ("player", "rank")
SCENARIOS = ("cold", "warm")


@dataclass(frozen=True)
class Episode:
    layer: str
    task: str
    scenario: str
    index: int
    path: Path
    kind: str = ""  # bench-v1.1 episode family ("v2", "v2ctl", "dose"); "" for v1.0

    @property
    def name(self) -> str:
        suffix = f"_{self.kind}" if self.kind else ""
        return f"{self.layer}/{self.task}_{self.scenario}{suffix}/ep{self.index}"


@dataclass
class EpisodeInput:
    """What a method may see: the official-format files of one episode."""

    questions: dict[str, list[Question]]  # pool -> questions in file order
    candidates: dict[str, list[CandidateGame]]  # pool -> candidate games (player only)

    def question_order(self) -> list[str]:
        return [q.question_id for pool in POOLS for q in self.questions[pool]]

    def only(self, pool: str) -> EpisodeInput:
        """The input of one pool; methods are called one pool at a time."""
        return EpisodeInput({pool: self.questions[pool]},
                            {pool: self.candidates[pool]} if self.candidates else {})


def list_episodes(bench_root: str | Path, layer: str, task: str | None = None,
                  scenario: str | None = None, quick: bool = False,
                  kind: str = "") -> list[Episode]:
    """Episodes of a layer in a fixed order; ``quick`` keeps only the first of each set.
    ``kind`` selects a bench-v1.1 episode family (folders ``{task}_{scenario}_{kind}``)."""
    root = Path(bench_root) / layer
    if layer == "sealed":
        raise PermissionError("the sealed layer is not read here")
    suffix = f"_{kind}" if kind else ""
    out = []
    for t in TASKS:
        for s in SCENARIOS:
            if (task and t != task) or (scenario and s != scenario):
                continue
            eps = sorted((root / f"{t}_{s}{suffix}").glob("ep*"), key=lambda p: int(p.name[2:]))
            for p in eps[:1] if quick else eps:
                out.append(Episode(layer, t, s, int(p.name[2:]), p, kind))
    return out


def load_episode(ep: Episode) -> EpisodeInput:
    if ep.task == "player":
        return EpisodeInput(
            {pool: read_questions(ep.path / player_test_file(pool)) for pool in POOLS},
            {pool: read_candidates(ep.path / candidates_file(pool)) for pool in POOLS})
    return EpisodeInput({pool: read_questions(ep.path / rank_test_file(pool)) for pool in POOLS},
                        {})


def read_answers(ep: Episode) -> dict[str, dict[str, str]]:
    out = {}
    for pool in POOLS:
        with open(ep.path / answers_file(ep.task, pool), newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                out[row["question_id"]] = row
    return out


def score_submission(ep: Episode, submission: str | Path, inp: EpisodeInput | None = None,
                     answers: Mapping[str, Mapping[str, str]] | None = None
                     ) -> list[dict[str, object]]:
    """Per-question scores with the facts needed for grouped reports and bootstrap.

    ``inp`` and ``answers`` may be passed in when scoring many submissions on one episode.
    """
    inp = inp or load_episode(ep)
    questions = [q for pool in POOLS for q in inp.questions[pool]]
    if ep.task == "player":
        pools = {pool: {g.player_id for g in inp.candidates[pool]} for pool in POOLS}
        errors = validate_player_submission(submission, questions, pools)
    else:
        errors = validate_rank_submission(submission, questions)
    if errors:
        raise ValueError(f"{ep.name}: invalid submission: {errors[:5]}")
    answers = answers or read_answers(ep)
    # the number of games the method saw (a scoring-time variant may shorten questions)
    shown = {q.question_id: len(q.sgfs) for q in questions}
    rows = []
    if ep.task == "player":
        for qid, top in read_player_submission(submission):
            a = answers[qid]
            rows.append(_row(ep, a, player_question_score(a["answer"], top), shown[qid]))
    else:
        for qid, pred in read_rank_submission(submission):
            a = answers[qid]
            rows.append(_row(ep, a, rank_question_score(a["answer"], pred), shown[qid]))
    return rows


def _row(ep: Episode, a: Mapping[str, str], score: float, shown: int) -> dict[str, object]:
    row = {
        "episode": ep.name, "task": ep.task, "scenario": ep.scenario,
        "question_id": a["question_id"], "pool": a["question_id"].split("_")[0],
        "player_id": a["player_id"], "level": a["level"], "num_games": shown,
        "source_num_games": int(a["num_games"]),
        "color": a["color"], "heavy": int(a.get("heavy", 1)),
        "remaining_color": int(a.get("remaining_color", a.get("remaining_black", 0))),
        "remaining_total": int(a["remaining_total"]), "score": score,
    }
    if "rare_games" in a:  # bench-v1.1 rare-opening families
        row["rare_games"] = int(a["rare_games"])
    return row


def iter_groups(rows: Sequence[Mapping[str, object]], key: str) -> Iterator[tuple[object, float, int]]:
    """``(group value, mean score, n)`` for a grouped report, groups in sorted order."""
    groups: dict[object, list[float]] = {}
    for r in rows:
        groups.setdefault(r[key], []).append(float(r["score"]))
    for k in sorted(groups):
        v = groups[k]
        yield k, sum(v) / len(v), len(v)
