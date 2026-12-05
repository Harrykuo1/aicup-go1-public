"""Generate the bench-v1.1 rare-opening families for `player` cold (bench-v1.0 is untouched).

``player_cold_v2``: questions of rare-opening games only; ``player_cold_v2ctl``: its paired
control; ``player_cold_dose``: 0/3/5/7/10 rare games per 10-game question (``rare_games``).

    PYTHONHASHSEED=0 uv run --locked python -m aicup_go.bench.build_v2 \\
        --config configs/bench/v1.1.toml --data data/raw/v1.0/training --out data/bench/v1.1
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import time
import tomllib
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from aicup_go.bench.build import PLAYER_ANSWER_COLUMNS, _write_csv, file_records, sha256_file
from aicup_go.bench.corpus import BenchConfig, Corpus, load_config, load_corpus
from aicup_go.bench.evaluate import Episode, list_episodes, load_episode, read_answers
from aicup_go.bench.layout import answers_file, candidates_file, player_test_file
from aicup_go.bench.split import LAYERS, POOLS, Player, deal_sizes, make_split
from aicup_go.common.features import opening_matrix, opening_moves
from aicup_go.common.repro import derive_seed, git_state
from aicup_go.common.symmetry import canonical
from aicup_go.submit.formats import CandidateGame, Question, write_candidates, write_questions

KINDS = ("v2", "v2ctl", "dose")
V2_ANSWER_COLUMNS = [*PLAYER_ANSWER_COLUMNS, "rare_games"]


@dataclass(frozen=True)
class VariantConfig:
    version: str
    seed: int
    base: str  # the bench-v1.0 config this builds on
    rare_moves: int
    rare_max_count: int
    min_rare_games: int
    query_sizes: tuple[int, ...]
    v2_episodes: int
    dose_rare_counts: tuple[int, ...]
    dose_size: int
    dose_episodes: int

    def __post_init__(self) -> None:
        if max(self.query_sizes) > self.min_rare_games:
            raise ValueError("every asked player must have enough rare games for any size")
        if max(self.dose_rare_counts) > min(self.min_rare_games, self.dose_size):
            raise ValueError("dose questions cannot hold more rare games than allowed")


def load_variant_config(path: str | Path) -> VariantConfig:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    for k in ("query_sizes", "dose_rare_counts"):
        raw[k] = tuple(raw[k])
    return VariantConfig(**raw)


def vrng(vcfg: VariantConfig, *keys: object) -> random.Random:
    return random.Random(derive_seed(vcfg.seed, "bench-v1.1", *keys))


def pattern_rows(corpus: Corpus, rows: Sequence[int], k: int) -> dict[int, tuple[int, ...]]:
    """Canonical first-``k`` own moves (black) of each corpus row."""
    m = opening_matrix([corpus.sgf[r] for r in rows], ["B"] * len(rows), k)
    canon, _ = canonical(m)
    return {r: tuple(int(x) for x in c) for r, c in zip(rows, canon)}


def pattern_sgf(sgf: str, k: int) -> tuple[int, ...]:
    m = np.full((1, k), -1, dtype=np.int16)
    own = opening_moves(sgf, "B", k)
    m[0, :len(own)] = own
    return tuple(int(x) for x in canonical(m)[0][0])


@dataclass
class PoolDraw:
    refs: dict[str, list[int]]  # every fold member -> reference rows
    rare: dict[str, list[int]]  # member -> rare rows outside the references
    rest: dict[str, list[int]]  # member -> all black rows outside the references
    queries: dict[str, dict[str, list[int]]] = field(default_factory=dict)  # kind -> asked -> rows
    rare_games: dict[str, dict[str, int]] = field(default_factory=dict)  # kind -> asked -> count


def draw_refs(members: Sequence[str], black: Mapping[str, Sequence[int]],
              pattern: Mapping[int, tuple[int, ...]], n_refs: int, max_count: int,
              rng: random.Random) -> PoolDraw:
    """References for every member, and each member's rare and remaining rows (corpus order). A
    game is rare when the player's own first moves (``pattern``, canonical orientation) appear at
    most ``max_count`` times in the player's references."""
    refs, rare, rest = {}, {}, {}
    for p in sorted(members):
        ref = rng.sample(list(black[p]), n_refs)
        chosen = set(ref)
        counts = Counter(pattern[r] for r in ref)
        rest[p] = [r for r in black[p] if r not in chosen]
        rare[p] = [r for r in rest[p] if counts[pattern[r]] <= max_count]
        refs[p] = ref
    return PoolDraw(refs, rare, rest)


def draw_v2(members, black, pattern, players: Mapping[str, Player], n_refs: int,
            vcfg: VariantConfig, rng: random.Random) -> PoolDraw:
    """One pool of the rare-opening test and its paired control, from one draw."""
    d = draw_refs(members, black, pattern, n_refs, vcfg.rare_max_count, rng)
    asked = [p for p in sorted(members) if len(d.rare[p]) >= vcfg.min_rare_games]
    sizes = deal_sizes(asked, players, vcfg.query_sizes, rng)
    d.queries = {"v2": {}, "v2ctl": {}}
    d.rare_games = {"v2": {}, "v2ctl": {}}
    for p in asked:
        rare_set = set(d.rare[p])
        d.queries["v2"][p] = rng.sample(d.rare[p], sizes[p])
        d.queries["v2ctl"][p] = rng.sample(d.rest[p], sizes[p])
        d.rare_games["v2"][p] = sizes[p]
        d.rare_games["v2ctl"][p] = sum(r in rare_set for r in d.queries["v2ctl"][p])
    return d


def draw_dose(members, black, pattern, players: Mapping[str, Player], n_refs: int,
              vcfg: VariantConfig, rng: random.Random) -> PoolDraw:
    """One pool of dose questions: ``dose_size`` games, of which ``r`` are rare."""
    d = draw_refs(members, black, pattern, n_refs, vcfg.rare_max_count, rng)
    common = {}
    for p in d.rest:
        rare_set = set(d.rare[p])
        common[p] = [r for r in d.rest[p] if r not in rare_set]
    asked = [p for p in sorted(members) if len(d.rare[p]) >= vcfg.min_rare_games
             and len(common[p]) >= vcfg.dose_size]
    doses = deal_sizes(asked, players, vcfg.dose_rare_counts, rng)
    d.queries = {"dose": {}}
    d.rare_games = {"dose": {}}
    for p in asked:
        r = doses[p]
        d.queries["dose"][p] = rng.sample(d.rare[p], r) + rng.sample(common[p], vcfg.dose_size - r)
        d.rare_games["dose"][p] = r
    return d


def write_pool(corpus: Corpus, players: Mapping[str, Player], ep_dir: Path, pool: str,
               refs: Mapping[str, list[int]], queries: Mapping[str, list[int]],
               rare_games: Mapping[str, int], rng: random.Random) -> None:
    """Candidate, question and answer files of one pool. Every member is a candidate; only
    ``queries`` members are asked. With the same ``rng`` state, references and asked players,
    two calls write byte-identical candidate files and the same question ids."""
    members = sorted(refs)
    aliases = dict(zip(members, (f"{pool}_p_{k:04d}"
                                 for k in rng.sample(range(1, len(members) + 1), len(members)))))
    pairs = [(p, r) for p in members for r in refs[p]]
    ids = rng.sample(range(1, len(pairs) + 1), len(pairs))
    cands = [CandidateGame(f"{pool}_g_{k:06d}", aliases[p], corpus.sgf[r], "B")
             for (p, r), k in zip(pairs, ids)]
    rng.shuffle(cands)
    order = sorted(queries)
    rng.shuffle(order)
    questions, answers = [], []
    for j, p in enumerate(order, start=1):
        qid = f"{pool}_q_{j:04d}"
        rows = list(queries[p])
        rng.shuffle(rows)
        questions.append(Question(qid, tuple(corpus.sgf[r] for r in rows), ("B",) * len(rows)))
        answers.append([qid, aliases[p], p, players[p].level, len(rows), "B", 0, 0,
                        rare_games[p]])
    ep_dir.mkdir(parents=True, exist_ok=True)
    write_candidates(ep_dir / candidates_file(pool), cands)
    write_questions(ep_dir / player_test_file(pool), questions)
    _write_csv(ep_dir / answers_file("player", pool), V2_ANSWER_COLUMNS, answers)


class VariantBuilder:
    def __init__(self, corpus: Corpus, cfg: BenchConfig, vcfg: VariantConfig) -> None:
        self.corpus, self.cfg, self.vcfg = corpus, cfg, vcfg
        self.games = corpus.games_by_player()
        self.split = make_split(corpus, self.games, cfg)

    def black_and_patterns(self, layer: str):
        members = self.split.player_members[LAYERS[layer][0]]
        black = {p: self.games[p]["B"] for p in members}
        rows = sorted(r for p in members for r in black[p])
        return members, black, pattern_rows(self.corpus, rows, self.vcfg.rare_moves)

    def build_layer(self, layer: str, out: Path) -> dict[str, object]:
        if layer not in ("dev", "confirm"):
            raise ValueError("bench-v1.1 families exist for dev and confirm only")
        vcfg, players = self.vcfg, self.split.players
        members, black, pattern = self.black_and_patterns(layer)
        counts: dict[str, object] = {}
        for e in range(vcfg.v2_episodes):
            for pool in POOLS:
                d = draw_v2(members, black, pattern, players, self.cfg.player_refs, vcfg,
                            vrng(vcfg, "v2", layer, e, pool))
                for kind in ("v2", "v2ctl"):
                    write_pool(self.corpus, players, out / layer / f"player_cold_{kind}" /
                               f"ep{e + 1}", pool, d.refs, d.queries[kind], d.rare_games[kind],
                               vrng(vcfg, "write", layer, e, pool))
                counts[f"v2/ep{e + 1}/{pool}"] = {
                    "asked": len(d.queries["v2"]),
                    "sizes": dict(sorted(Counter(map(len, d.queries["v2"].values())).items())),
                    "control_rare_share": round(sum(d.rare_games["v2ctl"].values()) / max(
                        1, sum(map(len, d.queries["v2ctl"].values()))), 4)}
        for e in range(vcfg.dose_episodes):
            for pool in POOLS:
                d = draw_dose(members, black, pattern, players, self.cfg.player_refs, vcfg,
                              vrng(vcfg, "dose", layer, e, pool))
                write_pool(self.corpus, players, out / layer / "player_cold_dose" / f"ep{e + 1}",
                           pool, d.refs, d.queries["dose"], d.rare_games["dose"],
                           vrng(vcfg, "write-dose", layer, e, pool))
                counts[f"dose/ep{e + 1}/{pool}"] = {
                    "asked": len(d.queries["dose"]),
                    "rare_games": dict(sorted(Counter(d.rare_games["dose"].values()).items()))}
        return counts


# ---- checks (re-read the written files) -------------------------------------------------

def check_family(ep: Episode, corpus: Corpus, row_of: Mapping[str, int],
                 black: Mapping[str, Sequence[int]], cfg: BenchConfig,
                 vcfg: VariantConfig) -> list[str]:
    """Structure, ownership, overlap, rarity and eligibility of one rare-opening episode;
    ``black`` maps each fold member to all of its black rows."""
    problems: list[str] = []
    members = list(black)
    inp = load_episode(ep)
    answers = read_answers(ep)
    member_set = set(members)
    allowed = {vcfg.dose_size} if ep.kind == "dose" else set(vcfg.query_sizes)
    for pool in POOLS:
        where = f"{ep.name} {pool}"
        by_alias: dict[str, list[int]] = {}
        for g in inp.candidates[pool]:
            if g.color != "B" or not g.player_id.startswith(f"{pool}_p_"):
                problems.append(f"{where}: bad candidate {g.game_id}")
            by_alias.setdefault(g.player_id, []).append(row_of.get(g.sgf, -1))
        owner_of = {}
        for alias, rows in by_alias.items():
            owners = {corpus.player_id[r] for r in rows if r >= 0}
            if -1 in rows or len(owners) != 1 or len(rows) != cfg.player_refs \
                    or len(set(rows)) != len(rows):
                problems.append(f"{where}: candidate {alias} is not {cfg.player_refs} games of "
                                "one player")
            owner_of[alias] = owners.pop() if len(owners) == 1 else None
        if set(owner_of.values()) != member_set:
            problems.append(f"{where}: candidates are not exactly the fold's members")
        ref_rows = {r for rows in by_alias.values() for r in rows}
        # each alias's reference patterns, recomputed from the written candidate file
        ref_counts = {alias: Counter(pattern_sgf(corpus.sgf[r], vcfg.rare_moves)
                                     for r in rows if r >= 0) for alias, rows in by_alias.items()}
        asked = Counter()
        sizes = Counter()
        for q in inp.questions[pool]:
            a = answers.get(q.question_id)
            if a is None or not q.question_id.startswith(f"{pool}_q_"):
                problems.append(f"{where}: bad question {q.question_id}")
                continue
            asked[a["answer"]] += 1
            sizes[len(q.sgfs)] += 1
            rows = [row_of.get(s, -1) for s in q.sgfs]
            if -1 in rows or len(set(rows)) != len(rows):
                problems.append(f"{where} {q.question_id}: unknown or repeated game")
                continue
            if owner_of.get(a["answer"]) != a["player_id"] \
                    or {corpus.player_id[r] for r in rows} != {a["player_id"]} \
                    or any(corpus.color[r] != "B" for r in rows):
                problems.append(f"{where} {q.question_id}: games are not the answer's black games")
            if ref_rows & set(rows):
                problems.append(f"{where} {q.question_id}: a query game is a reference game")
            if len(q.sgfs) not in allowed or int(a["num_games"]) != len(q.sgfs):
                problems.append(f"{where} {q.question_id}: size {len(q.sgfs)} not allowed")
            counts = ref_counts.get(a["answer"], Counter())
            n_rare = sum(counts[pattern_sgf(s, vcfg.rare_moves)] <= vcfg.rare_max_count
                         for s in q.sgfs)
            # eligibility: enough rare games outside the references
            own_refs = set(by_alias.get(a["answer"], []))
            left = [r for r in black.get(a["player_id"], []) if r not in own_refs]
            capacity = sum(counts[pattern_sgf(corpus.sgf[r], vcfg.rare_moves)]
                           <= vcfg.rare_max_count for r in left)
            if capacity < vcfg.min_rare_games:
                problems.append(f"{where} {q.question_id}: the answer has only {capacity} rare "
                                "games")
            if n_rare != int(a["rare_games"]):
                problems.append(f"{where} {q.question_id}: {n_rare} rare games, answer file says "
                                f"{a['rare_games']}")
            if ep.kind == "v2" and n_rare != len(q.sgfs):
                problems.append(f"{where} {q.question_id}: not every query game is rare")
            if ep.kind == "dose" and n_rare not in vcfg.dose_rare_counts:
                problems.append(f"{where} {q.question_id}: dose {n_rare} not allowed")
        if any(n != 1 for n in asked.values()):
            problems.append(f"{where}: an answer is asked twice")
        if ep.kind != "dose" and len(sizes) > 1 and max(sizes.values()) - min(sizes.values()) > 1:
            problems.append(f"{where}: unbalanced sizes {dict(sizes)}")
    return problems


def check_pairing(v2: Episode, ctl: Episode) -> list[str]:
    """The control shares the candidate files, question ids, answers and sizes."""
    problems = []
    for pool in POOLS:
        if sha256_file(v2.path / candidates_file(pool)) != sha256_file(ctl.path /
                                                                         candidates_file(pool)):
            problems.append(f"{ctl.name} {pool}: candidate file differs from {v2.name}")
    a, b = read_answers(v2), read_answers(ctl)
    same = {q: (x["answer"], x["player_id"], x["num_games"]) for q, x in a.items()}
    if same != {q: (x["answer"], x["player_id"], x["num_games"]) for q, x in b.items()}:
        problems.append(f"{ctl.name}: questions do not pair with {v2.name}")
    return problems


def check_candidates_unseen(eps: Sequence[Episode], corpus: Corpus, row_of: Mapping[str, int],
                            mask: np.ndarray) -> list[str]:
    """Every candidate, asked or not, is cold: none of its players' games are in training."""
    trained = {corpus.player_id[r] for r in np.flatnonzero(mask)}
    problems = []
    for ep in eps:
        inp = load_episode(ep)
        owners = {corpus.player_id[row_of[g.sgf]] for pool in POOLS
                  for g in inp.candidates[pool] if g.sgf in row_of}
        if owners & trained:
            problems.append(f"{ep.name}: {len(owners & trained)} candidates are in training")
    return problems


def run_variant_checks(corpus: Corpus, builder: VariantBuilder, out: Path,
                       layers: Sequence[str],
                       controls: Callable[[Episode], dict[str, float]] | None = None
                       ) -> dict[str, object]:
    from aicup_go.bench.checks import (
        RowIndex,
        check_leaks,
        check_membership,
        check_no_raw_ids,
        control_problems,
        run_controls,
    )
    from aicup_go.bench.split import LAYER_ROLES, training_mask, warm_plan

    index = RowIndex(corpus)
    warm = {f: warm_plan(builder.games, builder.split, builder.cfg, f) for f in ("A", "B")}
    result: dict[str, object] = {}
    for layer in layers:
        members = builder.split.player_members[LAYERS[layer][0]]
        black = {p: builder.games[p]["B"] for p in members}
        eps = {k: list_episodes(out, layer, "player", "cold", kind=k) for k in KINDS}
        flat = [ep for k in KINDS for ep in eps[k]]
        mask = training_mask(corpus, builder.split, LAYER_ROLES[layer][0], warm)
        problems: list[str] = []
        for ep in flat:
            problems += check_family(ep, corpus, index.row_of, black, builder.cfg,
                                     builder.vcfg)
        for v2, ctl in zip(eps["v2"], eps["v2ctl"]):
            problems += check_pairing(v2, ctl)
        if len(eps["v2"]) != builder.vcfg.v2_episodes or len(eps["v2ctl"]) != len(eps["v2"]) \
                or len(eps["dose"]) != builder.vcfg.dose_episodes:
            problems.append(f"{layer}: missing episodes")
        problems += check_leaks(flat, index, mask)
        problems += check_membership(flat, builder.split, layer)
        problems += check_candidates_unseen(flat, corpus, index.row_of, mask)
        problems += check_no_raw_ids(flat, corpus)
        ctl_scores = {}
        for ep in flat:
            ctl_scores[ep.name] = (controls or run_controls)(ep)
            problems += control_problems(ep.name, ctl_scores[ep.name])
        result[layer] = {"episodes": len(flat), "problems": problems, "controls": ctl_scores}
    return result


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, help="the bench-v1.1 variant config")
    ap.add_argument("--data", required=True, help="directory with train_{level}.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", nargs="+", default=["dev", "confirm"])
    ap.add_argument("--manifest", help="default: bench/v{version}/manifest.json")
    ap.add_argument("--base-manifest", default="bench/v1.0/manifest.json")
    args = ap.parse_args(argv)
    vcfg = load_variant_config(args.config)
    cfg = load_config(vcfg.base)
    base = json.loads(Path(args.base_manifest).read_text(encoding="utf-8"))
    as_dict = {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(cfg).items()}
    if as_dict != base["config"]:
        raise SystemExit("the base config differs from the bench-v1.0 manifest")
    out = Path(args.out)
    t0 = time.time()
    corpus = load_corpus(args.data)
    builder = VariantBuilder(corpus, cfg, vcfg)
    counts = {layer: builder.build_layer(layer, out) for layer in args.layers}
    checks = run_variant_checks(corpus, builder, out, args.layers)
    state = git_state()
    manifest = {
        "bench_version": vcfg.version,
        "base": {"config": as_dict, "manifest_sha256": sha256_file(Path(args.base_manifest))},
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(vcfg).items()},
        "generator": {k: state[k] for k in ("commit", "branch", "dirty")},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS")},
        "layers": args.layers,
        "counts": counts,
        "checks": checks,
        "files": file_records(out),
        "seconds": round(time.time() - t0, 1),
    }
    path = Path(args.manifest or f"bench/v{vcfg.version}/manifest.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    n_problems = sum(len(c["problems"]) for c in checks.values())
    print(f"wrote {len(manifest['files'])} files in {manifest['seconds']} s; manifest {path}; "
          f"{n_problems} check problems")
    return 1 if n_problems else 0


if __name__ == "__main__":
    raise SystemExit(main())

