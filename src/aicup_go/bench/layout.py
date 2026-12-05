"""File names of a bench episode: the official test-file names plus the scorer-only answers."""

from __future__ import annotations

FILE_TAG = {"pub": "public", "priv": "private"}


def candidates_file(pool: str) -> str:
    return f"player_identification_candidates_{FILE_TAG[pool]}.csv"


def player_test_file(pool: str) -> str:
    return f"player_identification_test_{FILE_TAG[pool]}.csv"


def rank_test_file(pool: str) -> str:
    return f"rank_prediction_test_{FILE_TAG[pool]}.csv"


def answers_file(task: str, pool: str) -> str:
    return f"answers/{task}_{FILE_TAG[pool]}.csv"
