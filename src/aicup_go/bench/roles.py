"""Training data of a model role, for training scripts.

Training code asks for a role name and gets the corpus plus a boolean mask of the rows it may
train on; the exclusions come from the split, never from a hand-written list.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from aicup_go.bench.corpus import BenchConfig, Corpus, load_config, load_corpus
from aicup_go.bench.split import PRACTICE_ROLES, ROLES, make_split, training_mask, warm_plan


class PackedStrings:
    """Many strings in one byte buffer, so forked data-loader workers do not copy them."""

    def __init__(self, strings: list[str]) -> None:
        encoded = [s.encode() for s in strings]
        self.offsets = np.zeros(len(encoded) + 1, dtype=np.int64)
        np.cumsum([len(b) for b in encoded], out=self.offsets[1:])
        self.data = np.frombuffer(b"".join(encoded), dtype=np.uint8)

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, i: int) -> str:
        return self.data[self.offsets[i]:self.offsets[i + 1]].tobytes().decode()


def load_role(config: str | Path, data: str | Path, role: str,
              practice_config: str | Path | None = None
              ) -> tuple[BenchConfig, Corpus, np.ndarray]:
    """``practice_config`` is read only for the practice roles; it must build on the same bench
    config."""
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}; choose from {sorted(ROLES)}")
    if role == "M_S_warm":
        raise ValueError("M_S_warm needs the sealed warm hold-out, not generated here")
    cfg = load_config(config)
    corpus = load_corpus(data)
    games = corpus.games_by_player()
    split = make_split(corpus, games, cfg)
    warm = {f: warm_plan(games, split, cfg, f) for f in ("A", "B")}
    practice = None
    if role in PRACTICE_ROLES:
        from aicup_go.bench.practice import CONFIG, load_practice_config, practice_players
        pcfg = load_practice_config(practice_config or CONFIG)
        if load_config(pcfg.base) != cfg:
            raise ValueError("the practice config builds on another bench config")
        practice = practice_players(split, pcfg)
    return cfg, corpus, training_mask(corpus, split, role, warm, practice)


def mask_fingerprint(mask: np.ndarray) -> str:
    """SHA-256 of a training mask; stored with trained weights."""
    return hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()
