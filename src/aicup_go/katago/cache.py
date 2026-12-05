"""Cache KataGo's judgement of every position (``build``), and measure the engine (``speed``).

``build --games exam|train|files`` writes a run directory with ``positions.npz`` (games keyed by
the BLAKE2b-128 of their SGF text, one array per ``engine.FIELDS``) and ``games.csv``; ``speed``
times every network and thread count and checks that a second run gives identical numbers.

    PYTHONHASHSEED=0 uv run --locked python -m aicup_go.katago.cache build --games exam --layer dev
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import queue
import socket
import threading
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from aicup_go.bench.build_v2 import load_variant_config
from aicup_go.bench.corpus import load_config
from aicup_go.bench.evaluate import Episode, list_episodes, load_episode
from aicup_go.bench.roles import load_role, mask_fingerprint
from aicup_go.bench.run import verify_inputs, verify_practice_inputs, verify_variant_inputs
from aicup_go.bench.scoring import LEVELS
from aicup_go.bench.variants import GENERATED
from aicup_go.common.repro import derive_seed, require_hash_seed
from aicup_go.common.runs import check_clean, new_run_dir, sha256_file, write_json, write_run_meta
from aicup_go.katago.assets import ENGINE, NETS, engine_env, engine_version, fetch, install_engine
from aicup_go.katago.engine import FIELDS, KOMI, RULES, Engine, write_config
from aicup_go.submit.formats import read_questions


def game_key(sgf: str) -> str:
    return hashlib.blake2b(sgf.encode(), digest_size=16).hexdigest()


def sample_rows(rows_by_player: Mapping[str, Sequence[int]], n_players: int, n_games: int,
                rng: np.random.Generator) -> list[int]:
    """Up to ``n_games`` rows of each of up to ``n_players`` players (players in sorted order,
    so the draw does not depend on dict order)."""
    players = sorted(rows_by_player)
    out: list[int] = []
    for j in np.sort(rng.choice(len(players), size=min(n_players, len(players)), replace=False)):
        rows = rows_by_player[players[j]]
        take = np.sort(rng.choice(len(rows), size=min(n_games, len(rows)), replace=False))
        out += [rows[k] for k in take]
    return out


def train_games(args: argparse.Namespace):
    _, corpus, mask = load_role(args.config, args.data, args.role)
    by_level: dict[str, dict[str, list[int]]] = {lv: defaultdict(list) for lv in LEVELS}
    for r in np.flatnonzero(mask):
        by_level[corpus.level[r]][corpus.player_id[r]].append(int(r))
    rows: list[int] = []
    for lv in LEVELS:
        rng = np.random.default_rng(derive_seed(args.seed, "katago-train", args.role, lv))
        rows += sample_rows(by_level[lv], args.players_per_level, args.games_per_player, rng)
    games = [(game_key(corpus.sgf[r]), corpus.sgf[r]) for r in rows]
    meta = [{"key": k, "level": corpus.level[r], "game_id": corpus.game_id[r],
             "player_id": corpus.player_id[r], "color": corpus.color[r]}
            for (k, _), r in zip(games, rows)]
    inputs = {"role": args.role, "train_mask_sha256": mask_fingerprint(mask), "seed": args.seed,
              "players_per_level": args.players_per_level,
              "games_per_player": args.games_per_player}
    return games, meta, inputs


def episode_games(episodes: Sequence[Episode]) -> list[tuple[str, str]]:
    """Every distinct game of the episodes' questions and candidate references, by key."""
    seen: dict[str, str] = {}
    for ep in episodes:
        inp = load_episode(ep)
        for qs in inp.questions.values():
            for q in qs:
                for sgf in q.sgfs:
                    seen.setdefault(game_key(sgf), sgf)
        for cands in inp.candidates.values():
            for g in cands:
                seen.setdefault(game_key(g.sgf), g.sgf)
    return sorted(seen.items())


def exam_games(args: argparse.Namespace):
    """Every distinct game of the layer's ``--task`` episodes (cold and warm, both pools; for
    `player` the candidates' reference games too). ``--v11`` adds the layer's bench-v1.1
    `player` families (rare openings, their control pools, the dose curve). The
    ``practice`` layer reads the practice exam."""
    manifest_path = Path(f"bench/v{load_config(args.config).version}/manifest.json")
    if args.layer == "practice":
        if args.v11:
            raise SystemExit("the practice exam has no bench-v1.1 families")
        practice_manifest = Path("bench/practice/manifest.json")
        episodes = list_episodes(args.bench_practice, "practice", task=args.task)
        inputs = verify_practice_inputs(
            args.practice_config, json.loads(practice_manifest.read_text(encoding="utf-8")),
            Path(args.bench_practice), episodes, manifest_path)
        if inputs["missing_episodes"]:
            raise SystemExit(f"episodes missing from {args.bench_practice}: "
                             f"{inputs['missing_episodes']}")
        inputs["manifest_sha256"] = sha256_file(practice_manifest)
        inputs["task"] = args.task
        games = episode_games(episodes)
        return games, [{"key": k} for k, _ in games], inputs
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    episodes = list_episodes(args.bench, args.layer, task=args.task)
    inputs = verify_inputs(args.config, manifest, Path(args.bench), episodes)
    if inputs["missing_episodes"]:
        raise SystemExit(f"episodes missing from {args.bench}: {inputs['missing_episodes']}")
    inputs["manifest_sha256"] = sha256_file(manifest_path)
    inputs["task"] = args.task
    if args.v11:
        if args.task != "player":
            raise SystemExit("bench-v1.1 families exist for `player` only")
        v11_path = Path(f"bench/v{load_variant_config(args.variant_config).version}"
                        "/manifest.json")
        v11 = json.loads(v11_path.read_text(encoding="utf-8"))
        inputs["v11"] = {"manifest_sha256": sha256_file(v11_path), "files": {}}
        for kind in GENERATED:
            eps = list_episodes(args.bench_v11, args.layer, task="player", scenario="cold",
                                kind=kind)
            got = verify_variant_inputs(args.variant_config, v11, Path(args.bench_v11), eps,
                                        manifest_path)
            if got["missing_episodes"]:
                raise SystemExit(f"episodes missing from {args.bench_v11}: "
                                 f"{got['missing_episodes']}")
            inputs["v11"]["files"].update(got["files"])
            episodes += eps
    games = episode_games(episodes)
    return games, [{"key": k} for k, _ in games], inputs


def file_games(args: argparse.Namespace):
    """Every distinct game of the given question files, e.g. the official test files."""
    seen: dict[str, str] = {}
    for path in args.files:
        for q in read_questions(path):
            for sgf in q.sgfs:
                seen.setdefault(game_key(sgf), sgf)
    games = sorted(seen.items())
    return games, [{"key": k} for k, _ in games], {
        "files": {str(f): sha256_file(f) for f in args.files}}


def run_engine(exe: Path, model: Path, cfg: Path, games: Sequence[tuple[str, str]],
               in_flight: int, processes: int = 1, progress: int = 0,
               query_options: Mapping[str, object] | None = None):
    """Analyse ``games`` with ``processes`` engines side by side, each taking every
    ``processes``-th game. With one-position batches (``threads = 1``) a position's numbers
    depend only on that position, so the split cannot change them."""
    engines = [Engine(exe, model, cfg, engine_env(), query_options) for _ in range(processes)]
    out: queue.Queue = queue.Queue()

    def work(eng: Engine, chunk: Sequence[tuple[str, str]]) -> None:
        try:
            for item in eng.analyze(chunk, in_flight):
                out.put(item)
        except Exception as e:  # noqa: BLE001 -- re-raised by the main thread
            out.put(e)

    results: dict[str, dict[str, np.ndarray]] = {}
    errors: dict[str, str] = {}
    positions = 0
    t0 = time.time()
    for i, eng in enumerate(engines):
        threading.Thread(target=work, args=(eng, games[i::processes]), daemon=True).start()
    try:
        for done in range(1, len(games) + 1):
            try:
                item = out.get(timeout=1800)
            except queue.Empty:
                raise RuntimeError(f"no result for 30 minutes after {done - 1} games") from None
            if isinstance(item, Exception):
                raise item
            key, arrays, err = item
            if arrays is None:
                errors[key] = err
            else:
                results[key] = arrays
                positions += len(arrays["winrate"])
            if progress and done % progress == 0:
                rate = positions / (time.time() - t0)
                eta = (len(games) - done) / done * (time.time() - t0) / 60
                print(f"{done}/{len(games)} games, {rate:.0f} positions/s, {eta:.0f} min left",
                      flush=True)
    finally:
        for eng in engines:
            eng.close()
    warnings = [w for eng in engines for w in getattr(eng, "warnings", [])]
    return results, errors, time.time() - t0, warnings


def save_positions(path: Path, results: Mapping[str, Mapping[str, np.ndarray]]) -> int:
    keys = sorted(results)
    offset = np.zeros(len(keys) + 1, dtype=np.int64)
    np.cumsum([len(results[k]["winrate"]) for k in keys], out=offset[1:])
    arrays = {f: np.concatenate([results[k][f] for k in keys]) if keys else np.zeros(0, dt)
              for f, dt in FIELDS.items()}
    np.savez_compressed(path, key=np.array(keys, dtype="S32"), offset=offset, **arrays)
    return int(offset[-1])


class PositionCache:
    """A ``positions.npz``, looked up by SGF text."""

    def __init__(self, path: str | Path) -> None:
        z = np.load(path)
        self.offset = z["offset"]
        self.arrays = {f: z[f] for f in FIELDS}
        self.index = {k.decode(): i for i, k in enumerate(z["key"])}

    def __len__(self) -> int:
        return len(self.index)

    def game(self, sgf: str) -> dict[str, np.ndarray] | None:
        i = self.index.get(game_key(sgf))
        if i is None:
            return None
        a, b = self.offset[i], self.offset[i + 1]
        return {f: v[a:b] for f, v in self.arrays.items()}


def compare(a: Mapping[str, Mapping[str, np.ndarray]], b: Mapping[str, Mapping[str, np.ndarray]]
            ) -> dict[str, object]:
    """Whether two analyses of the same games agree bit for bit, and the largest differences."""
    keys = sorted(set(a) & set(b))
    identical = set(a) == set(b)
    worst: dict[str, float] = {}
    for f in FIELDS:
        x = np.concatenate([a[k][f] for k in keys]).astype(np.float64)
        y = np.concatenate([b[k][f] for k in keys]).astype(np.float64)
        same = np.array_equal(x, y, equal_nan=True)
        identical &= same
        d = np.abs(x - y)
        worst[f] = float(np.nanmax(d)) if d.size and not same else 0.0
    return {"games": len(keys), "identical": bool(identical), "max_abs_diff": worst}


def speed(args: argparse.Namespace, run_dir: Path, exe: Path) -> dict[str, object]:
    """Batched runs (one engine, ``--threads`` positions per batch) and deterministic runs (one
    position per batch, ``--det-processes`` engines side by side); the last setting of each kind
    runs twice."""
    games, _, inputs = train_games(args)
    threads = [int(t) for t in args.threads.split(",")]
    procs = [int(p) for p in args.det_processes.split(",")]
    settings = [(t, 1) for t in threads] + [(1, p) for p in procs]
    rows, checks = [], {}
    for net in args.nets.split(","):
        model = fetch(NETS[net])
        runs = {}
        for t, p in [*settings, (threads[-1], 1), (1, procs[-1])]:
            cfg = write_config(run_dir / f"katago_t{t}.cfg", run_dir / "katago_logs", t,
                               not args.fp32)
            res, err, sec, _ = run_engine(exe, model, cfg, games, args.in_flight, p)
            n = sum(len(v["winrate"]) for v in res.values())
            rows.append({"net": net, "threads": t, "processes": p, "games": len(res),
                         "failed": len(err), "positions": n, "seconds": round(sec, 2),
                         "positions_per_second": round(n / sec, 1)})
            print(rows[-1], flush=True)
            runs.setdefault((t, p), []).append(res)
        b, d = runs[(threads[-1], 1)], runs[(1, procs[-1])]
        checks[net] = {"batched_repeat": compare(b[0], b[1]),
                       "deterministic_repeat": compare(d[0], d[1]),
                       "deterministic_split": compare(runs[(1, procs[0])][0], d[0]),
                       "batched_vs_deterministic": compare(b[0], d[0])}
        print(net, json.dumps(checks[net]), flush=True)
    return {"inputs": inputs, "speed": rows, "repeatability": checks}


def best_processes(runs_root: str, net: str) -> int:
    """The fastest deterministic setting of ``net`` in the latest speed run on the same host."""
    for d in sorted(Path(runs_root).glob("*_rank_katago-speed"), reverse=True):
        meta = json.loads((d / "run.json").read_text(encoding="utf-8"))
        if meta["env"]["host"] != socket.gethostname() or not (d / "summary.json").exists():
            continue
        rows = [r for r in json.loads((d / "summary.json").read_text(encoding="utf-8"))["speed"]
                if r["net"] == net and r["threads"] == 1]
        if rows:
            return max(rows, key=lambda r: r["positions_per_second"])["processes"]
    raise SystemExit(f"no speed run of {net} on the same host; run `speed` first or set "
                     "--processes")


def build(args: argparse.Namespace, run_dir: Path, exe: Path) -> dict[str, object]:
    load = {"exam": exam_games, "train": train_games, "files": file_games}[args.games]
    games, meta, inputs = load(args)
    if args.limit:  # smoke tests only
        games, meta = games[:args.limit], meta[:args.limit]
        inputs["limit"] = args.limit
    write_json(run_dir / "inputs.json", inputs)
    model = fetch(NETS[args.net])
    cfg = write_config(run_dir / "katago.cfg", run_dir / "katago_logs", args.threads,
                       not args.fp32)
    if args.processes == 0:
        args.processes = best_processes(args.runs, args.net)
    print(f"{len(games)} games with {args.net}", flush=True)
    res, err, sec, warnings = run_engine(exe, model, cfg, games, args.in_flight, args.processes,
                                         progress=1000, query_options={
                                             "komi": args.komi, "history": args.history})
    n = save_positions(run_dir / "positions.npz", res)
    with open(run_dir / "games.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[*meta[0], "status"] if meta else ["key", "status"])
        w.writeheader()
        for m in meta:
            w.writerow({**m, "status": "ok" if m["key"] in res else "failed"})
    return {"net": args.net, "games": len(games), "failed": len(err), "positions": n,
            "seconds": round(sec, 1), "threads": args.threads, "processes": args.processes,
            "fp16": not args.fp32, "reproducible": args.threads == 1,
            "positions_per_second": round(n / sec, 1) if sec else None,
            "errors": dict(list(err.items())[:20]), "warnings": warnings[:20]}


def main(argv: Sequence[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default="configs/bench/v1.toml")
    common.add_argument("--data", default="data/raw/v1.0/training")
    common.add_argument("--bench", default="data/bench/v1.0")
    common.add_argument("--runs", default="runs")
    common.add_argument("--role", default="M_A", help="training sample: whose training rows")
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--in-flight", type=int, default=256, help="games queued in the engine")
    common.add_argument("--fp32", action="store_true", help="full precision on the GPU")
    common.add_argument("--allow-dirty", action="store_true")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("speed", parents=[common])
    sp.add_argument("--nets", default=",".join(NETS))
    sp.add_argument("--threads", default="64,128,256", help="batched runs")
    sp.add_argument("--det-processes", default="1,4,8", help="deterministic runs")
    sp.add_argument("--players-per-level", type=int, default=3)
    sp.add_argument("--games-per-player", type=int, default=10)
    bp = sub.add_parser("build", parents=[common])
    bp.add_argument("--net", default="g170e-b20", choices=sorted(NETS))
    bp.add_argument("--games", required=True, choices=["exam", "train", "files"])
    bp.add_argument("--task", default="rank", choices=["rank", "player"],
                    help="whose exam episodes for --games exam")
    bp.add_argument("--v11", action="store_true",
                    help="--games exam --task player: add the bench-v1.1 families")
    bp.add_argument("--variant-config", default="configs/bench/v1.1.toml")
    bp.add_argument("--bench-v11", default="data/bench/v1.1")
    bp.add_argument("--files", nargs="+", default=[], help="question files for --games files")
    bp.add_argument("--name", default="test", help="cache label for --games files")
    bp.add_argument("--layer", default="dev", choices=["dev", "confirm", "practice"])
    bp.add_argument("--practice-config", default="configs/bench/practice.toml")
    bp.add_argument("--bench-practice", default="data/bench/practice")
    bp.add_argument("--threads", type=int, default=1,
                    help="positions per batch; only 1 repeats exactly")
    bp.add_argument("--processes", type=int, default=0,
                    help="engines side by side; 0: the fastest in the latest speed run")
    bp.add_argument("--players-per-level", type=int, default=150)
    bp.add_argument("--games-per-player", type=int, default=20)
    bp.add_argument("--limit", type=int, default=0, help="first N games only (smoke tests)")
    bp.add_argument("--komi", type=float, default=KOMI,
                    help="a check (games without komi); not the default: a cache of its own")
    bp.add_argument("--history", action="store_true",
                    help="a check: the network sees the moves before each position")
    args = ap.parse_args(argv)
    require_hash_seed()
    state = check_clean(args.allow_dirty)
    exe = install_engine()
    task = "rank"
    if args.cmd == "speed":
        slug = "katago-speed"
    else:
        which = {"exam": args.layer, "train": args.role, "files": args.name}[args.games]
        if args.games == "exam":
            # `player` exam caches are named *_player_katago-*, so the `rank` methods'
            # latest_cache("katago-...-exam-<layer>") can never pick one up
            task = args.task
            which += "-v11" if args.v11 else ""
        # a check's cache is named apart, so latest_cache never takes it for the real one
        which += ("-hist" if args.history else "") + (
            f"-komi{args.komi:g}" if args.komi != KOMI else "")
        slug = f"katago-{args.net}-{args.games}-{which}"
    run_dir = new_run_dir(args.runs, task, slug)
    write_run_meta(run_dir, vars(args), state)
    summary: dict[str, object] = {
        "engine": engine_version(exe), "engine_zip_sha256": ENGINE.sha256, "rules": RULES,
        "komi": getattr(args, "komi", KOMI), "history": getattr(args, "history", False),
        "nets": {k: NETS[k].sha256 for k in NETS}}
    summary.update(speed(args, run_dir, exe) if args.cmd == "speed" else build(args, run_dir, exe))
    write_json(run_dir / "summary.json", summary)
    print(f"wrote {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
