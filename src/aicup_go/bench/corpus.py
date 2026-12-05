"""The training corpus in a fixed order, plus the benchmark settings.

Rows are sorted by (level file, game_id) so every later random draw is reproducible. A game
is identified by its row index here and by ``(level, game_id)`` on disk: ``game_id`` is only
unique inside one level file.
"""

from __future__ import annotations

import tomllib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from aicup_go.bench.scoring import LEVEL_INDEX, LEVELS
from aicup_go.submit.formats import iter_training

COLORS = ("B", "W")


@dataclass(frozen=True)
class BenchConfig:
    version: str
    seed: int
    heavy_min_black: int
    n_anchors: int
    player_refs: int
    query_sizes: tuple[int, ...]
    warm_player_hold: int
    rank_subjects_per_level: int
    rank_heavy_per_level: int
    rank_min_color_games: int
    rank_min_total_games: int
    player_cold_episodes: int
    player_warm_episodes: int
    rank_cold_episodes: int
    rank_warm_episodes: int

    def __post_init__(self) -> None:
        if self.warm_player_hold < self.player_refs + max(self.query_sizes):
            raise ValueError("warm_player_hold must cover the references and the longest query")
        if self.heavy_min_black < self.warm_player_hold:
            raise ValueError("heavy players need at least warm_player_hold black games")
        if self.rank_subjects_per_level % (2 * len(self.query_sizes)):
            raise ValueError("rank_subjects_per_level must split evenly into pub/priv x sizes")
        if self.rank_min_color_games < max(self.query_sizes):
            raise ValueError("rank subjects must have enough games for the longest query")
        if self.rank_min_total_games <= max(self.query_sizes):
            raise ValueError("warm rank subjects must keep at least one game in training")


def load_config(path: str | Path) -> BenchConfig:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    raw["query_sizes"] = tuple(raw["query_sizes"])
    return BenchConfig(**raw)


@dataclass
class Corpus:
    level: list[str]
    game_id: list[str]
    player_id: list[str]
    color: list[str]
    sgf: list[str]

    def __len__(self) -> int:
        return len(self.game_id)

    def key(self, i: int) -> tuple[str, str]:
        return self.level[i], self.game_id[i]

    def games_by_player(self) -> dict[str, dict[str, list[int]]]:
        """``{player_id: {"B": [row, ...], "W": [...]}}`` with rows in corpus order."""
        out: dict[str, dict[str, list[int]]] = defaultdict(lambda: {c: [] for c in COLORS})
        for i, (pid, color) in enumerate(zip(self.player_id, self.color)):
            out[pid][color].append(i)
        return dict(out)


def corpus_from_rows(rows: list[tuple[str, str, str, str, str]]) -> Corpus:
    """Build a corpus from ``(level, game_id, player_id, color, sgf)`` rows in any order."""
    rows = sorted(rows, key=lambda r: (LEVEL_INDEX[r[0]], r[1]))
    keys = [(r[0], r[1]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate (level, game_id)")
    if len({r[4] for r in rows}) != len(rows):
        # Evaluation games are mapped back to rows by their SGF text.
        raise ValueError("duplicate sgf_content")
    for r in rows:
        if r[3] not in COLORS:
            raise ValueError(f"bad color {r[3]!r}")
    cols = list(zip(*rows)) if rows else [[]] * 5
    return Corpus(*(list(c) for c in cols))


def load_corpus(root: str | Path) -> Corpus:
    """Read ``train_{level}.csv`` for all ten levels from ``root``."""
    rows = []
    for level in LEVELS:
        for g in iter_training(Path(root) / f"train_{level}.csv"):
            if g.rank != level:
                raise ValueError(f"train_{level}.csv: row {g.game_id} has rank {g.rank}")
            rows.append((level, g.game_id, g.player_id, g.color, g.sgf))
    return corpus_from_rows(rows)
