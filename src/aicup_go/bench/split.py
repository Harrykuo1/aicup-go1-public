"""Player split and warm hold-outs for bench-v1.

Heavy players (enough black games to be candidates) are split into evaluation folds A, B and S,
topped up with non-heavy rank subjects; the most active heavy players are anchors that always
stay in training. A model that evaluates a fold cold never sees its members' games; warm
questions come from games held out of the other fold. Training data is requested by role name
only (``training_mask``).
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from aicup_go.bench.corpus import COLORS, BenchConfig, Corpus
from aicup_go.bench.scoring import LEVELS
from aicup_go.common.repro import derive_seed

FOLDS = ("A", "B", "S")
POOLS = ("pub", "priv")
# role -> (fold excluded entirely, fold whose warm hold-out is excluded)
ROLES: dict[str, tuple[str | None, str | None]] = {
    "M_A": ("A", "B"),
    "M_B": ("B", "A"),
    "M_S_cold": ("S", None),
    "M_S_warm": (None, "S"),
    "final": (None, None),
    "M_P": ("A", "B"),  # M_A without the practice hold-out
}
# roles that also exclude the practice hold-out
PRACTICE_ROLES = frozenset({"M_P"})
# layer -> (cold fold, warm fold, role that is evaluated on it); "sealed" is fold S, a part of the
# training set held back from everyday checks (not the official test data)
LAYERS: dict[str, tuple[str, str]] = {"dev": ("A", "B"), "confirm": ("B", "A"), "sealed": ("S", "S")}
LAYER_ROLES = {"dev": ("M_A", "M_A"), "confirm": ("M_B", "M_B"), "sealed": ("M_S_cold", "M_S_warm"),
               "practice": ("M_P", "M_P")}
# roles whose weights may be scored on a layer: M_P trains on a subset of M_A's rows, so it is
# valid for dev too
ACCEPTED_ROLES = {"dev": ("M_A", "M_P"), "confirm": ("M_B",), "sealed": ("M_S_cold",),
                  "practice": ("M_P",)}


def rng_for(cfg: BenchConfig, *keys: object) -> random.Random:
    return random.Random(derive_seed(cfg.seed, "bench", cfg.version, *keys))


@dataclass(frozen=True)
class Player:
    player_id: str
    level: str
    n_black: int
    n_white: int

    @property
    def total(self) -> int:
        return self.n_black + self.n_white

    def count(self, color: str) -> int:
        return self.n_black if color == "B" else self.n_white


def player_table(corpus: Corpus, games: Mapping[str, Mapping[str, list[int]]]) -> dict[str, Player]:
    levels: dict[str, set[str]] = defaultdict(set)
    for pid, level in zip(corpus.player_id, corpus.level):
        levels[pid].add(level)
    out = {}
    for pid in sorted(games):
        if len(levels[pid]) != 1:
            raise ValueError(f"player {pid} appears in several levels {sorted(levels[pid])}")
        out[pid] = Player(pid, levels[pid].pop(), len(games[pid]["B"]), len(games[pid]["W"]))
    return out


@dataclass
class Split:
    players: dict[str, Player]
    heavy: frozenset[str]
    anchors: frozenset[str]
    fold_of: dict[str, str]  # every fold member (heavy member or rank subject) -> fold
    player_members: dict[str, tuple[str, ...]]  # fold -> heavy members, sorted
    rank_subjects: dict[str, tuple[str, ...]]  # fold -> rank subjects, sorted

    def group(self, pid: str) -> str:
        if pid in self.anchors:
            return "anchor"
        return self.fold_of.get(pid, "train")


def make_split(corpus: Corpus, games: Mapping[str, Mapping[str, list[int]]],
               cfg: BenchConfig) -> Split:
    players = player_table(corpus, games)
    heavy = {p for p, info in players.items() if info.n_black >= cfg.heavy_min_black}
    anchors = set(sorted(heavy, key=lambda p: (-players[p].total, p))[:cfg.n_anchors])
    rest = sorted(heavy - anchors)
    if len(rest) % len(FOLDS):
        raise ValueError(f"{len(rest)} non-anchor heavy players do not split into {len(FOLDS)} folds")

    # Stratify by level x activity tercile, then deal round-robin so folds are exactly equal.
    rng = rng_for(cfg, "split", "folds")
    order: list[str] = []
    for level in LEVELS:
        members = sorted((p for p in rest if players[p].level == level),
                         key=lambda p: (players[p].total, p))
        for t in range(3):
            stratum = [p for i, p in enumerate(members) if i * 3 // len(members) == t]
            rng.shuffle(stratum)
            order.extend(stratum)
    fold_of = {p: FOLDS[i % len(FOLDS)] for i, p in enumerate(order)}
    player_members = {f: tuple(sorted(p for p in rest if fold_of[p] == f)) for f in FOLDS}

    # rank subjects: up to rank_heavy_per_level heavy members, topped up with non-heavy players.
    rng = rng_for(cfg, "split", "rank-subjects")
    subjects: dict[str, list[str]] = {f: [] for f in FOLDS}
    for level in LEVELS:
        need = {}
        for f in FOLDS:
            members = sorted(p for p in player_members[f] if players[p].level == level)
            chosen = rng.sample(members, min(cfg.rank_heavy_per_level, len(members)))
            subjects[f].extend(chosen)
            need[f] = cfg.rank_subjects_per_level - len(chosen)
        eligible = sorted(
            p for p, info in players.items()
            if info.level == level and p not in heavy
            and max(info.n_black, info.n_white) >= cfg.rank_min_color_games
            and info.total >= cfg.rank_min_total_games)
        rng.shuffle(eligible)
        pos = 0
        for f in FOLDS:
            if pos + need[f] > len(eligible):
                raise ValueError(f"level {level}: not enough non-heavy rank subjects")
            for p in eligible[pos:pos + need[f]]:
                subjects[f].append(p)
                fold_of[p] = f
            pos += need[f]
    return Split(players, frozenset(heavy), frozenset(anchors), fold_of, player_members,
                 {f: tuple(sorted(s)) for f, s in subjects.items()})


def by_level(pids: Sequence[str], players: Mapping[str, Player]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {level: [] for level in LEVELS}
    for p in sorted(pids):
        out[players[p].level].append(p)
    return out


def assign_rank_slots(subjects: Mapping[str, list[str]], n_episodes: int,
                      sizes: Sequence[int], rng: random.Random) -> dict[str, list[tuple[str, int]]]:
    """Give every subject one ``(pool, size)`` slot per episode.

    Per level, subjects form ``len(sizes)`` groups that rotate through the sizes (a Latin square),
    so each subject gets different sizes across episodes; each group is split evenly into pub and
    priv. With 80 subjects per level this yields 10 questions per level and size in each file.
    """
    k = len(sizes)
    slots: dict[str, list[tuple[str, int]]] = {}
    for level in LEVELS:
        subs = sorted(subjects.get(level, []))
        if not subs:
            continue
        if len(subs) % (2 * k):
            raise ValueError(f"level {level}: {len(subs)} subjects do not split into 2 x {k}")
        rng.shuffle(subs)
        g = len(subs) // k
        groups = [subs[i * g:(i + 1) * g] for i in range(k)]
        for p in subs:
            slots[p] = []
        for e in range(n_episodes):
            for gi, group in enumerate(groups):
                members = group[:]
                rng.shuffle(members)
                for j, p in enumerate(members):
                    slots[p].append((POOLS[0] if j < g // 2 else POOLS[1], sizes[(gi + e) % k]))
    return slots


def deal_sizes(members: Sequence[str], players: Mapping[str, Player], sizes: Sequence[int],
               rng: random.Random) -> dict[str, int]:
    """Query size per candidate: equal counts overall, as even as possible within each level."""
    order: list[str] = []
    for level_members in by_level(members, players).values():
        rng.shuffle(level_members)
        order.extend(level_members)
    offset = rng.randrange(len(sizes))
    return {p: sizes[(i + offset) % len(sizes)] for i, p in enumerate(order)}


@dataclass
class WarmPlan:
    """Games of one fold's members held out for warm questions."""

    fold: str
    player_hold: dict[str, list[int]] = field(default_factory=dict)  # heavy member -> black rows
    rank_slots: dict[str, list[tuple[str, int]]] = field(default_factory=dict)
    rank_color: dict[str, str] = field(default_factory=dict)
    rank_rows: dict[str, list[int]] = field(default_factory=dict)  # questions use prefixes

    def held(self) -> set[int]:
        rows: set[int] = set()
        for r in self.player_hold.values():
            rows.update(r)
        for r in self.rank_rows.values():
            rows.update(r)
        return rows


def warm_plan(games: Mapping[str, Mapping[str, list[int]]], split: Split, cfg: BenchConfig,
              fold: str, salt: str = "") -> WarmPlan:
    if fold == "S" and not salt:
        raise ValueError("the sealed fold's warm hold-out needs a salt")
    plan = WarmPlan(fold)
    rng = rng_for(cfg, "warm", fold, salt, "player-hold")
    for p in split.player_members[fold]:
        plan.player_hold[p] = rng.sample(games[p]["B"], cfg.warm_player_hold)
    plan.rank_slots = assign_rank_slots(by_level(split.rank_subjects[fold], split.players),
                                        cfg.rank_warm_episodes, cfg.query_sizes,
                                        rng_for(cfg, "warm", fold, salt, "rank-slots"))
    rng = rng_for(cfg, "warm", fold, salt, "rank-games")
    for p in split.rank_subjects[fold]:
        qmax = max(q for _, q in plan.rank_slots[p])
        color = rng.choice([c for c in COLORS if len(games[p][c]) >= qmax])
        if color == "B" and p in plan.player_hold:
            rows = plan.player_hold[p][:qmax]
        else:
            rows = rng.sample(games[p][color], qmax)
        plan.rank_color[p] = color
        plan.rank_rows[p] = rows
    held = plan.held()
    for p in set(plan.player_hold) | set(plan.rank_rows):
        left = sum(1 for c in COLORS for r in games[p][c] if r not in held)
        if left < 1:
            raise ValueError(f"warm player {p} would have no game left in training")
    return plan


def training_mask(corpus: Corpus, split: Split, role: str,
                  warm: Mapping[str, WarmPlan],
                  practice: Collection[str] | None = None) -> np.ndarray:
    """Boolean mask over corpus rows that ``role`` may train on; the practice roles also need
    the practice hold-out (``practice``: its player ids)."""
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}; choose from {sorted(ROLES)}")
    fold, warm_fold = ROLES[role]
    mask = np.ones(len(corpus), dtype=bool)
    if role in PRACTICE_ROLES:
        if practice is None:
            raise ValueError(f"role {role} needs the practice hold-out")
        held = frozenset(practice)
        mask &= np.array([pid not in held for pid in corpus.player_id])
    if fold is not None:
        members = {p for p, f in split.fold_of.items() if f == fold}
        mask &= np.array([pid not in members for pid in corpus.player_id])
    if warm_fold is not None:
        if warm_fold not in warm:
            raise ValueError(f"role {role} needs the warm plan of fold {warm_fold}")
        held = np.fromiter(sorted(warm[warm_fold].held()), dtype=np.int64)
        mask[held] = False
    return mask
