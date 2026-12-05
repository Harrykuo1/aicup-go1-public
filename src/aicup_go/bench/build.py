"""Generate bench-v1 question files in the official schema.

Writes ``split/`` and ``{layer}/{task}_{scenario}/ep{n}/`` (pub + priv, with ``answers/`` for the
scorer) under ``--out``, with fresh random aliases per pool; manifest in ``bench/v{version}/``.

    PYTHONHASHSEED=0 uv run --locked python -m aicup_go.bench.build \\
        --config configs/bench/v1.toml --data data/raw/v1.0/training --out data/bench/v1.0
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from aicup_go.bench.corpus import COLORS, BenchConfig, Corpus, load_config, load_corpus
from aicup_go.bench.layout import answers_file, candidates_file, player_test_file, rank_test_file
from aicup_go.bench.split import (
    FOLDS,
    LAYERS,
    POOLS,
    Split,
    WarmPlan,
    assign_rank_slots,
    by_level,
    deal_sizes,
    make_split,
    rng_for,
    warm_plan,
)
from aicup_go.common.repro import git_state
from aicup_go.submit.formats import CandidateGame, Question, write_candidates, write_questions

PLAYER_ANSWER_COLUMNS = ["question_id", "answer", "player_id", "level", "num_games", "color",
                         "remaining_black", "remaining_total"]
RANK_ANSWER_COLUMNS = ["question_id", "answer", "player_id", "level", "num_games", "color",
                       "heavy", "remaining_color", "remaining_total"]


def _write_csv(path: Path, columns: Sequence[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(columns)
        w.writerows(rows)


class Builder:
    def __init__(self, corpus: Corpus, cfg: BenchConfig) -> None:
        self.corpus = corpus
        self.cfg = cfg
        self.games = corpus.games_by_player()
        self.split: Split = make_split(corpus, self.games, cfg)
        self.warm: dict[str, WarmPlan] = {f: warm_plan(self.games, self.split, cfg, f)
                                          for f in ("A", "B")}

    # ---- helpers -------------------------------------------------------------------------
    def _remaining(self, pid: str, held: set[int]) -> tuple[int, int, int]:
        left = {c: sum(1 for r in self.games[pid][c] if r not in held) for c in COLORS}
        return left["B"], left["W"], left["B"] + left["W"]

    def _player_pool(self, ep_dir: Path, pool: str, draws: Mapping[str, tuple[list[int], list[int]]],
                     rng, held: set[int] | None) -> None:
        players = self.split.players
        members = sorted(draws)
        aliases = dict(zip(members, (f"{pool}_p_{k:04d}"
                                     for k in rng.sample(range(1, len(members) + 1), len(members)))))
        refs = [(p, r) for p in members for r in draws[p][0]]
        ids = rng.sample(range(1, len(refs) + 1), len(refs))
        cands = [CandidateGame(f"{pool}_g_{k:06d}", aliases[p], self.corpus.sgf[r], "B")
                 for (p, r), k in zip(refs, ids)]
        rng.shuffle(cands)
        order = members[:]
        rng.shuffle(order)
        questions, answers = [], []
        for j, p in enumerate(order, start=1):
            qid = f"{pool}_q_{j:04d}"
            rows = draws[p][1][:]
            rng.shuffle(rows)
            questions.append(Question(qid, tuple(self.corpus.sgf[r] for r in rows),
                                      ("B",) * len(rows)))
            rem = self._remaining(p, held) if held is not None else (0, 0, 0)
            answers.append([qid, aliases[p], p, players[p].level, len(rows), "B", rem[0], rem[2]])
        ep_dir.mkdir(parents=True, exist_ok=True)
        write_candidates(ep_dir / candidates_file(pool), cands)
        write_questions(ep_dir / player_test_file(pool), questions)
        _write_csv(ep_dir / answers_file("player", pool), PLAYER_ANSWER_COLUMNS, answers)

    def _rank_pool(self, ep_dir: Path, pool: str, items: list[tuple[str, str, list[int]]],
                   rng, held: set[int] | None) -> None:
        players = self.split.players
        items = sorted(items)
        rng.shuffle(items)
        questions, answers = [], []
        for j, (p, color, rows) in enumerate(items, start=1):
            qid = f"{pool}_q_{j:04d}"
            rows = rows[:]
            rng.shuffle(rows)
            questions.append(Question(qid, tuple(self.corpus.sgf[r] for r in rows),
                                      (color,) * len(rows)))
            heavy = int(p in self.split.heavy)
            if held is None:
                rem_color = rem_total = 0
            else:
                b, w, rem_total = self._remaining(p, held)
                rem_color = b if color == "B" else w
            answers.append([qid, players[p].level, p, players[p].level, len(rows), color, heavy,
                            rem_color, rem_total])
        ep_dir.mkdir(parents=True, exist_ok=True)
        write_questions(ep_dir / rank_test_file(pool), questions)
        _write_csv(ep_dir / answers_file("rank", pool), RANK_ANSWER_COLUMNS, answers)

    # ---- layers --------------------------------------------------------------------------
    def build_layer(self, layer: str, out: Path, salt: str = "") -> None:
        cfg, games, split = self.cfg, self.games, self.split
        cold_fold, warm_fold = LAYERS[layer]
        if layer == "sealed":
            if not salt:
                raise ValueError("the sealed layer needs a salt")
            warm = warm_plan(games, split, cfg, "S", salt)
        else:
            if salt:
                raise ValueError("only the sealed layer uses a salt")
            warm = self.warm[warm_fold]
        held = warm.held()
        base = out / layer
        refs = cfg.player_refs

        members = split.player_members[cold_fold]
        for e in range(cfg.player_cold_episodes):
            for pool in POOLS:
                rng = rng_for(cfg, layer, salt, "player", "cold", e, pool)
                sizes = deal_sizes(members, split.players, cfg.query_sizes, rng)
                draws = {}
                for p in members:
                    rows = rng.sample(games[p]["B"], refs + sizes[p])
                    draws[p] = (rows[:refs], rows[refs:])
                self._player_pool(base / "player_cold" / f"ep{e + 1}", pool, draws, rng, None)

        members = split.player_members[warm_fold]
        for e in range(cfg.player_warm_episodes):
            for pool in POOLS:
                rng = rng_for(cfg, layer, salt, "player", "warm", e, pool)
                sizes = deal_sizes(members, split.players, cfg.query_sizes, rng)
                draws = {}
                for p in members:
                    rows = rng.sample(warm.player_hold[p], len(warm.player_hold[p]))
                    draws[p] = (rows[:refs], rows[refs:refs + sizes[p]])
                self._player_pool(base / "player_warm" / f"ep{e + 1}", pool, draws, rng, held)

        subjects = split.rank_subjects[cold_fold]
        slots = assign_rank_slots(by_level(subjects, split.players), cfg.rank_cold_episodes,
                                  cfg.query_sizes, rng_for(cfg, layer, salt, "rank", "cold", "slots"))
        for e in range(cfg.rank_cold_episodes):
            rng = rng_for(cfg, layer, salt, "rank", "cold", e, "games")
            per_pool: dict[str, list[tuple[str, str, list[int]]]] = {p: [] for p in POOLS}
            for p in subjects:
                pool, q = slots[p][e]
                color = rng.choice([c for c in COLORS if len(games[p][c]) >= q])
                per_pool[pool].append((p, color, rng.sample(games[p][color], q)))
            for pool in POOLS:
                self._rank_pool(base / "rank_cold" / f"ep{e + 1}", pool, per_pool[pool],
                                rng_for(cfg, layer, salt, "rank", "cold", e, pool), None)

        subjects = split.rank_subjects[warm_fold]
        for e in range(cfg.rank_warm_episodes):
            per_pool = {p: [] for p in POOLS}
            for p in subjects:
                pool, q = warm.rank_slots[p][e]
                per_pool[pool].append((p, warm.rank_color[p], warm.rank_rows[p][:q]))
            for pool in POOLS:
                self._rank_pool(base / "rank_warm" / f"ep{e + 1}", pool, per_pool[pool],
                                rng_for(cfg, layer, salt, "rank", "warm", e, pool), held)

    def write_split(self, out: Path) -> None:
        split = self.split
        rows = []
        for p, info in split.players.items():
            rows.append([p, info.level, info.n_black, info.n_white, int(p in split.heavy),
                         split.group(p), int(p in split.player_members.get(split.group(p), ())),
                         int(p in split.rank_subjects.get(split.group(p), ()))])
        _write_csv(out / "split" / "players.csv",
                   ["player_id", "level", "n_black", "n_white", "heavy", "group",
                    "player_member", "rank_subject"], rows)
        held_rows = []
        for fold, plan in sorted(self.warm.items()):
            player_rows = {r for rows_ in plan.player_hold.values() for r in rows_}
            for r in sorted(plan.held()):
                use = "player" if r in player_rows else "rank"
                held_rows.append([fold, use, *self.corpus.key(r)])
        _write_csv(out / "split" / "held_games.csv", ["fold", "use", "level", "game_id"], held_rows)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_records(root: Path) -> dict[str, dict[str, object]]:
    out = {}
    for path in sorted(root.rglob("*.csv")):
        with open(path, newline="", encoding="utf-8") as f:
            n = sum(1 for _ in csv.reader(f)) - 1
        out[str(path.relative_to(root))] = {"sha256": sha256_file(path), "rows": n}
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True, help="directory with train_{level}.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", nargs="+", default=["dev", "confirm"])
    ap.add_argument("--manifest", help="default: bench/v{version}/manifest.json")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out = Path(args.out)
    t0 = time.time()
    corpus = load_corpus(args.data)
    builder = Builder(corpus, cfg)
    builder.write_split(out)
    for layer in args.layers:
        builder.build_layer(layer, out)
    from aicup_go.bench.checks import run_all_checks  # checks imports the scorer

    split = builder.split
    checks = run_all_checks(corpus, split, builder.warm, cfg, out, args.layers)
    state = git_state()
    manifest = {
        "bench_version": cfg.version,
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(cfg).items()},
        "generator": {k: state[k] for k in ("commit", "branch", "dirty")},
        # random.sample/shuffle may change across Python versions
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS")},
        "layers": args.layers,
        "counts": {
            "players": len(split.players),
            "heavy": len(split.heavy),
            "anchors": len(split.anchors),
            "player_members": {f: len(split.player_members[f]) for f in FOLDS},
            "rank_subjects": {f: len(split.rank_subjects[f]) for f in FOLDS},
            "rank_subjects_heavy": {f: sum(p in split.heavy for p in split.rank_subjects[f])
                                    for f in FOLDS},
            "warm_held_games": {f: len(plan.held()) for f, plan in builder.warm.items()},
        },
        "checks": checks,
        "files": file_records(out),
        "seconds": round(time.time() - t0, 1),
    }
    path = Path(args.manifest or f"bench/v{cfg.version}/manifest.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    n_problems = sum(len(c["problems"]) for c in checks.values())
    print(f"wrote {len(manifest['files'])} files in {manifest['seconds']} s; manifest {path}; "
          f"{n_problems} check problems")
    return 1 if n_problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
