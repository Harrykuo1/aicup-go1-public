"""Run a method on a bench layer and save a complete run directory under ``runs/``.

The run keeps the config, git state, environment, input fingerprints (checked against the bench
manifest), per-question outputs and scores, and a bootstrap summary. Methods see one pool at a
time; weights must come from a role the layer accepts. ``--variant``: see ``bench.variants``.

    PYTHONHASHSEED=0 uv run --locked python -m aicup_go.bench.run --method b0-player --layer dev
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from aicup_go.bench.build_v2 import load_variant_config
from aicup_go.bench.corpus import load_config
from aicup_go.bench.evaluate import (
    SCENARIOS,
    Episode,
    EpisodeInput,
    iter_groups,
    list_episodes,
    load_episode,
    score_submission,
)
from aicup_go.bench.roles import load_role, mask_fingerprint
from aicup_go.bench.scoring import LEVELS
from aicup_go.bench.split import ACCEPTED_ROLES, LAYER_ROLES, POOLS
from aicup_go.bench.variants import VARIANTS, apply_variant, describe, family, usual_variant
from aicup_go.common.repro import require_hash_seed
from aicup_go.common.runs import check_clean, new_run_dir, sha256_file, write_json, write_run_meta
from aicup_go.common.stats import paired_bootstrap
from aicup_go.submit.formats import write_player_submission, write_rank_submission

WARM_SHARES = (0.0, 0.25, 0.5, 0.75, 1.0)
REMAINING_BINS = ((0, 20), (20, 60), (60, 150), (150, 10**9))


TRAINED = ("pa", "seqstyle", "tokseq", "persona", "rb-net", "rb-net2")  # need --checkpoint


def method_registry() -> dict[str, Callable[[argparse.Namespace], object]]:
    from aicup_go.player.b0 import B0Player
    from aicup_go.player.events import EventBagPlayer
    from aicup_go.player.lsa import LsaShapePlayer
    from aicup_go.player.ngram import NgramPlayer
    from aicup_go.player.orderpairs import (
        GeoPairPlayer,
        OrderPairPlayer,
        ResponsePairPlayer,
        TriplePlayer,
    )
    from aicup_go.player.shapes import LocalShapePlayer
    from aicup_go.player.statedist import StateStylePlayer
    from aicup_go.rank.b0 import B0RankLevel, B0RankPlayer
    from aicup_go.rank.condperf import ConditionalPerformanceRank
    from aicup_go.rank.hmm import StateModelRank
    from aicup_go.rank.levelcount import LevelCountRank
    from aicup_go.rank.movequality import MoveQualityRank
    from aicup_go.rank.richer import RicherMoveQualityRank
    from aicup_go.rank.tokens import LevelTokenRank
    def style_player(args):
        from aicup_go.player.style import StylePlayer
        return StylePlayer(args.checkpoint)

    def rhythm(args):
        from aicup_go.player.rhythm import RhythmPlayer
        return RhythmPlayer(**json.loads(args.params or "{}"))

    def seq_style_player(args):
        from aicup_go.player.seqstyle import SeqStylePlayer
        return SeqStylePlayer(args.checkpoint, **json.loads(args.params or "{}"))

    def persona_player(args):
        from aicup_go.player.persona import PersonaPlayer
        return PersonaPlayer(args.checkpoint, **json.loads(args.params or "{}"))

    def tok_seq_player(args):
        from aicup_go.player.tokseq import TokSeqPlayer
        return TokSeqPlayer(args.checkpoint, **json.loads(args.params or "{}"))

    def tok_seq_ensemble(args):
        """``{"checkpoints": [...]}``; the role guard of ``members`` sees only a member's
        own ``checkpoint``, so each of these is checked here against the role it was given."""
        from aicup_go.player.tokseq import TokSeqEnsemble
        params = json.loads(args.params or "{}")
        role = getattr(args, "role", None)
        if role and role != "any":
            for c in params.get("checkpoints", []):
                check_checkpoint_role(c, role)
        return TokSeqEnsemble(**params)

    def tok_seq_pool_lr(args):
        """``{"checkpoints": [...], "C": 10}``; each checkpoint's role checked as in
        ``tokseq-ens``."""
        from aicup_go.player.tokseq import TokSeqPoolLR
        params = json.loads(args.params or "{}")
        role = getattr(args, "role", None)
        if role and role != "any":
            for c in params.get("checkpoints", []):
                check_checkpoint_role(c, role)
        return TokSeqPoolLR(**params)

    def level_member(mode: str):
        """``level-lr`` / ``level-match`` on a ``fit-both`` level network checkpoint
        (``rank.levelnet2``; ``--checkpoint``, its role is checked like any member's)."""
        def make(args):
            from aicup_go.player.level_lr import LevelPoolMember
            return LevelPoolMember(args.checkpoint, mode=mode, **json.loads(args.params or "{}"))
        return make

    def kg_lr(args):
        """KataGo Human SL's frozen per-move reading, per pool logistic (``kg-lr``)."""
        from aicup_go.player.kg_lr import KataGoPoolLR
        return KataGoPoolLR(**json.loads(args.params or "{}"))

    def kg_head(args):
        """A K-head's game vectors from ``kg_head cache``'s file, per pool logistic
        (``kg-head``; ``{"features", "head", "checkpoint"}``)."""
        from aicup_go.player.kg_head import KHeadCached
        return KHeadCached(**json.loads(args.params or "{}"))

    def hd_member(args):
        """The handicap field's habit (``hd``). ``{"canon": <canon.json>}`` reads each
        record's HD from ``submit.canon``'s record (the test files the members read have it taken
        out); without it the field is read from the record itself."""
        from aicup_go.player.hd_member import HDPoolMember, canon_lookup
        params = json.loads(args.params or "{}")
        canon = params.pop("canon", None)
        return HDPoolMember(**params, **({"hd": canon_lookup(canon)} if canon else {}))

    def level_net(args):
        from aicup_go.rank.levelnet import LevelNetRank
        return LevelNetRank(args.checkpoint)

    def level_net2(args):
        from aicup_go.rank.levelnet2 import BothSidesRank
        return BothSidesRank(args.checkpoint, **json.loads(args.params or "{}"))

    def members(args, task):
        """The members of a fusion or stack, ``--params``: ``{"members": [{"method", "params",
        "checkpoint"}, ...], ...}``. Every member's weights must come from the layer's role (or
        from ``args.role`` when set, e.g. ``final`` for upload files; ``any`` skips the check),
        and members fitted on training data get the same role."""
        spec = json.loads(args.params or "{}")
        role = getattr(args, "role", None) or LAYER_ROLES[args.layer][0]
        registry = method_registry()
        out, names = [], []
        for m in spec["members"]:
            if m.get("checkpoint") and role != "any":
                check_checkpoint_role(m["checkpoint"], role)
            # a nested fusion keeps "any" (else its own members would fall back to the layer's
            # role and refuse final weights); a single member gets the layer's role
            nested = "members" in m.get("params", {})
            sub = argparse.Namespace(params=json.dumps(m.get("params", {})),
                                     checkpoint=m.get("checkpoint"), layer=args.layer,
                                     runs=args.runs,
                                     role=role if nested or role != "any" else None)
            out.append(registry[m["method"]](sub))
            names.append(m["method"])
            if out[-1].task != task:
                raise SystemExit(f"{m['method']} is a {out[-1].task} method")
        return spec, out, names

    def fusion(args, task):
        """Members as above, ``"weights": [...]``; `rank` may add ``"floors"`` (one per
        member)."""
        from aicup_go.player.fusion import ScoreFusion
        from aicup_go.rank.fusion import LogLinearFusion
        spec, ms, names = members(args, task)
        weights = spec.get("weights", [1.0] * len(ms))
        if task == "player":
            return ScoreFusion(ms, weights, names)
        return LogLinearFusion(ms, weights, names, spec.get("floors"))

    def assign(args):
        """One player method's pool answered together (``player.assign``), behind its switch."""
        from aicup_go.player.assign import AssignPlayer
        spec, ms, names = members(args, "player")
        if len(ms) != 1:
            raise SystemExit("assign-player takes exactly one member")
        return AssignPlayer(ms[0], names[0], **{k: v for k, v in spec.items() if k != "members"})

    def snorm(args):
        """``{"members": [one player method], "k": 10}``; the member's pool scores replaced by
        the s-norm."""
        from aicup_go.player.assign import SnormPlayer
        spec, ms, names = members(args, "player")
        if len(ms) != 1:
            raise SystemExit("snorm-player takes exactly one member")
        return SnormPlayer(ms[0], names[0], **{k: v for k, v in spec.items() if k != "members"})

    return {
        "b0-player": lambda args: B0Player(k=8),
        "b0-player-k16": lambda args: B0Player(k=16),
        "b0-rank-level": lambda args: B0RankLevel(),
        "b0-rank-player": lambda args: B0RankPlayer(),
        "pa": style_player,
        "seqstyle": seq_style_player,
        "tokseq": tok_seq_player,
        "tokseq-ens": tok_seq_ensemble,
        "tokseq-lr": tok_seq_pool_lr,
        "level-lr": level_member("lr"),
        "level-match": level_member("match"),
        "kg-lr": kg_lr,
        "kg-head": kg_head,
        "hd": hd_member,
        "persona": persona_player,
        "pd": lambda args: NgramPlayer(**json.loads(args.params or "{}")),
        "events": lambda args: EventBagPlayer(**json.loads(args.params or "{}")),
        "rhythm": rhythm,
        "shapes": lambda args: LocalShapePlayer(**json.loads(args.params or "{}")),
        "order-pairs": lambda args: OrderPairPlayer(**json.loads(args.params or "{}")),
        "lsa-shapes": lambda args: LsaShapePlayer(**json.loads(args.params or "{}")),
        "response-pairs": lambda args: ResponsePairPlayer(**json.loads(args.params or "{}")),
        "geo-pairs": lambda args: GeoPairPlayer(**json.loads(args.params or "{}")),
        "triple-words": lambda args: TriplePlayer(**json.loads(args.params or "{}")),
        "pc": lambda args: StateStylePlayer(**json.loads(args.params or "{}")),
        "rb-count": lambda args: LevelCountRank(**json.loads(args.params or "{}")),
        "rb-net": level_net,
        "rb-net2": level_net2,
        "rc": lambda args: MoveQualityRank(layer=args.layer, role=layer_role(args),
                                           runs=args.runs, **json.loads(args.params or "{}")),
        "rc-plus": lambda args: RicherMoveQualityRank(
            layer=args.layer, role=layer_role(args), runs=args.runs,
            **json.loads(args.params or "{}")),
        "rank-condperf": lambda args: ConditionalPerformanceRank(
            layer=args.layer, role=layer_role(args), runs=args.runs,
            **json.loads(args.params or "{}")),
        "rank-tokens": lambda args: LevelTokenRank(
            layer=args.layer, role=layer_role(args), runs=args.runs,
            **json.loads(args.params or "{}")),
        "rank-hmm": lambda args: StateModelRank(
            layer=args.layer, role=layer_role(args), runs=args.runs,
            **json.loads(args.params or "{}")),
        "fusion-player": lambda args: fusion(args, "player"),
        "assign-player": assign,
        "snorm-player": snorm,
        "fusion-rank": lambda args: fusion(args, "rank"),
    }


def layer_role(args: argparse.Namespace) -> str:
    """The training role for this run: ``--role`` when given, else the layer's own role."""
    return getattr(args, "role", None) or LAYER_ROLES[args.layer][0]


def resolve_role(layer: str, role: str | None, checkpoint: str | None) -> str:
    """``role`` if given; else the checkpoint's role when the layer accepts it; else the layer's
    role. The result must be accepted for the layer."""
    if role is None and checkpoint:
        meta_path = Path(checkpoint).parent / "summary.json"
        if meta_path.exists():
            trained = json.loads(meta_path.read_text(encoding="utf-8")).get("role")
            if trained in ACCEPTED_ROLES[layer]:
                role = trained
    role = role or LAYER_ROLES[layer][0]
    if role not in ACCEPTED_ROLES[layer]:
        raise SystemExit(f"role {role} cannot be scored on the {layer} layer "
                         f"(accepted: {', '.join(ACCEPTED_ROLES[layer])})")
    return role


# ---- prediction ---------------------------------------------------------------------------

def predict_pools(method, inp: EpisodeInput) -> dict[str, tuple]:
    """Call ``method.predict`` once per pool, with only that pool's files."""
    out = {}
    for pool in POOLS:
        res = method.predict(inp.only(pool))
        if set(res) != {pool}:
            raise ValueError(f"{method.name} returned pools {sorted(res)} for pool {pool}")
        out[pool] = res[pool]
    return out


def to_predictions(task: str, raw: Mapping[str, tuple]) -> dict[str, object]:
    """Top-5 candidate ids (player) or a level (rank) per question id."""
    preds: dict[str, object] = {}
    for res in raw.values():
        if task == "player":
            cands, qids, s = res
            # ties broken by the candidates' order
            ranked = np.lexsort((np.broadcast_to(np.arange(len(cands)), s.shape), -s), axis=1)
            for i, q in enumerate(qids):
                preds[q] = [cands[j] for j in ranked[i, :5]]
        else:
            qids, s = res
            best = np.argmax(s, axis=1)  # the first (weakest) level wins ties
            for i, q in enumerate(qids):
                preds[q] = LEVELS[best[i]]
    return preds


def predictions_by_pool(method, inp: EpisodeInput) -> dict[str, object]:
    return to_predictions(method.task, predict_pools(method, inp))


def raw_arrays(task: str, raw: Mapping[str, tuple]) -> dict[str, np.ndarray]:
    arrays = {}
    for pool, res in raw.items():
        if task == "player":
            cands, qids, s = res
            arrays[f"{pool}_candidates"] = np.array(cands)
        else:
            qids, s = res
        arrays[f"{pool}_scores"] = np.asarray(s, dtype=np.float64)
        arrays[f"{pool}_questions"] = np.array(qids)
    return arrays


# ---- input binding ------------------------------------------------------------------------

def verify_inputs(cfg_path: str, manifest: Mapping, bench: Path,
                  episodes: Sequence[Episode]) -> dict[str, object]:
    """The config equals the manifest's and every input file matches its manifest SHA-256."""
    cfg = load_config(cfg_path)
    as_dict = {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(cfg).items()}
    if as_dict != manifest["config"]:
        diff = sorted(k for k in as_dict if as_dict[k] != manifest["config"].get(k))
        raise SystemExit(f"config differs from the bench manifest in {diff}; regenerate the bench")
    files = {}
    paths = [bench / "split" / "players.csv", bench / "split" / "held_games.csv"]
    for ep in episodes:
        paths += sorted(ep.path.rglob("*.csv"))
    for path in paths:
        rel = str(path.relative_to(bench))
        want = manifest["files"].get(rel, {}).get("sha256")
        got = sha256_file(path)
        if want != got:
            raise SystemExit(f"{rel} does not match the bench manifest; regenerate the bench")
        files[rel] = got
    expected = {str(Path(r).parent) for r in manifest["files"]
                if Path(r).parts[0] == episodes[0].layer and "answers" not in Path(r).parts
                and Path(r).parts[1].split("_")[0] == episodes[0].task}
    found = {str(ep.path.relative_to(bench)) for ep in episodes}
    return {"config": as_dict, "files": files, "missing_episodes": sorted(expected - found)}


def verify_variant_inputs(vcfg_path: str, manifest: Mapping, bench: Path,
                          episodes: Sequence[Episode], base_manifest: Path) -> dict[str, object]:
    """Like ``verify_inputs`` for the bench-v1.1 families: the variant config equals the v1.1
    manifest's, the v1.1 manifest was built on the current v1.0 manifest, and every file of
    the episodes matches."""
    vcfg = load_variant_config(vcfg_path)
    as_dict = {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(vcfg).items()}
    if as_dict != manifest["config"]:
        raise SystemExit("variant config differs from the bench-v1.1 manifest; regenerate it")
    if manifest["base"]["manifest_sha256"] != sha256_file(base_manifest):
        raise SystemExit("bench-v1.1 was built on another bench-v1.0 manifest; regenerate it")
    if not episodes:
        raise SystemExit(f"no episodes of this variant under {bench}; build bench-v1.1 first")
    files = {}
    for ep in episodes:
        for path in sorted(ep.path.rglob("*.csv")):
            rel = str(path.relative_to(bench))
            if manifest["files"].get(rel, {}).get("sha256") != sha256_file(path):
                raise SystemExit(f"{rel} does not match the bench-v1.1 manifest; regenerate it")
            files[rel] = manifest["files"][rel]["sha256"]
    folder = f"{episodes[0].task}_{episodes[0].scenario}_{episodes[0].kind}"
    expected = {str(Path(r).parent) for r in manifest["files"]
                if Path(r).parts[0] == episodes[0].layer and Path(r).parts[1] == folder
                and "answers" not in Path(r).parts}
    found = {str(ep.path.relative_to(bench)) for ep in episodes}
    return {"config": as_dict, "files": files, "missing_episodes": sorted(expected - found)}


def verify_practice_inputs(pcfg_path: str, manifest: Mapping, root: Path,
                           episodes: Sequence[Episode], base_manifest: Path) -> dict[str, object]:
    """Like ``verify_variant_inputs`` for the practice exam."""
    from aicup_go.bench.practice import load_practice_config
    pcfg = load_practice_config(pcfg_path)
    as_dict = {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(pcfg).items()}
    if as_dict != manifest["config"]:
        raise SystemExit("practice config differs from the practice manifest; regenerate it")
    if manifest["base"]["manifest_sha256"] != sha256_file(base_manifest):
        raise SystemExit("the practice exam was built on another bench-v1.0 manifest; regenerate")
    if not episodes:
        raise SystemExit(f"no practice episodes under {root}; build the practice exam first")
    files = {}
    paths = [root / "split" / "practice_players.csv"]
    for ep in episodes:
        paths += sorted(ep.path.rglob("*.csv"))
    for path in paths:
        rel = str(path.relative_to(root))
        if manifest["files"].get(rel, {}).get("sha256") != sha256_file(path):
            raise SystemExit(f"{rel} does not match the practice manifest; regenerate it")
        files[rel] = manifest["files"][rel]["sha256"]
    expected = {str(Path(r).parent) for r in manifest["files"]
                if Path(r).parts[0] == episodes[0].layer and "answers" not in Path(r).parts
                and Path(r).parts[1].split("_")[0] == episodes[0].task}
    found = {str(ep.path.relative_to(root)) for ep in episodes}
    return {"config": as_dict, "files": files, "missing_episodes": sorted(expected - found)}


def inputs_fingerprint(files: Mapping[str, str], variant: str) -> str:
    """SHA-256 of the input files, and of the variant when it is not the standard exam, so runs
    on different variants never look like the same exam."""
    payload: object = files if variant == "standard" else {"files": files,
                                                           "variant": describe(variant)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def check_checkpoint_role(checkpoint: str, role: str) -> dict[str, object]:
    """The weights must come from a training run of ``role``."""
    meta_path = Path(checkpoint).parent / "summary.json"
    if not meta_path.exists():
        raise SystemExit(f"{meta_path} missing: cannot tell which role trained these weights")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("role") != role:
        raise SystemExit(f"weights were trained as {meta.get('role')!r}; this layer needs {role!r}")
    return meta


# ---- reports ------------------------------------------------------------------------------

def level_player_counts(bench: Path) -> dict[str, int]:
    with open(bench / "split" / "players.csv", newline="", encoding="utf-8") as f:
        return dict(Counter(r["level"] for r in csv.DictReader(f)))


def summarize(rows: Sequence[dict[str, object]], level_players: Mapping[str, int] | None = None,
              seed: int = 0) -> dict[str, object]:
    out: dict[str, object] = {}
    for scenario in SCENARIOS:
        sub = [r for r in rows if r["scenario"] == scenario]
        if not sub:
            continue
        scores = np.array([float(r["score"]) for r in sub])
        ci = paired_bootstrap(np.zeros_like(scores), scores,
                              groups=[r["player_id"] for r in sub],
                              strata=[r["level"] for r in sub], seed=seed)
        by_level = {k: m for k, m, _ in iter_groups(sub, "level")}
        res: dict[str, object] = {
            "mean": round(float(scores.mean()), 4),
            "ci95": [round(ci.low, 4), round(ci.high, 4)],
            "se": round(ci.se, 5),
            "players": ci.n_units,
            "questions": len(sub),
            "by_episode": {k: round(m, 4) for k, m, _ in iter_groups(sub, "episode")},
            "by_num_games": {str(k): round(m, 4) for k, m, _ in iter_groups(sub, "num_games")},
            "by_level": {lv: round(by_level[lv], 4) for lv in LEVELS if lv in by_level},
        }
        if scenario == "warm":
            res["by_remaining_color"] = {}
            for lo, hi in REMAINING_BINS:
                v = [float(r["score"]) for r in sub if lo <= int(r["remaining_color"]) < hi]
                if v:
                    res["by_remaining_color"][f"{lo}-{hi - 1}" if hi < 10**9 else f"{lo}+"] = {
                        "mean": round(sum(v) / len(v), 4), "questions": len(v)}
        if sub[0]["task"] == "rank":
            res["by_heavy"] = {str(k): round(m, 4) for k, m, _ in iter_groups(sub, "heavy")}
            res["by_color"] = {k: round(m, 4) for k, m, _ in iter_groups(sub, "color")}
            if level_players:
                w = {lv: level_players.get(lv, 0) for lv in by_level}
                res["level_weighted_by_players"] = round(
                    sum(w[lv] * by_level[lv] for lv in by_level) / sum(w.values()), 4)
        out[scenario] = res
    if "cold" in out and "warm" in out:
        # A weighted estimate, not a mixed test: methods that use the whole test set would
        # behave differently on a real mixture.
        out["warm_share_curve"] = {str(p): round(p * out["warm"]["mean"]
                                                 + (1 - p) * out["cold"]["mean"], 4)
                                   for p in WARM_SHARES}
    return out


# ---- main ---------------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--method", required=True, choices=sorted(method_registry()))
    ap.add_argument("--layer", default="dev", choices=["dev", "confirm", "practice"])
    ap.add_argument("--role", help="training role of the weights / fitted data (default: the "
                    "checkpoint's role when the layer accepts it, else the layer's role)")
    ap.add_argument("--practice-config", default="configs/bench/practice.toml")
    ap.add_argument("--bench-practice", default="data/bench/practice")
    ap.add_argument("--quick", action="store_true", help="first episode of each set only")
    ap.add_argument("--config", default="configs/bench/v1.toml")
    ap.add_argument("--data", default="data/raw/v1.0/training")
    ap.add_argument("--bench", default="data/bench/v1.0")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--checkpoint", help="weights for trained methods")
    ap.add_argument("--slug", help="run name suffix; default: the method name")
    ap.add_argument("--params", help="method settings as JSON, e.g. '{\"order\": 2}'")
    ap.add_argument("--variant", default="standard", choices=VARIANTS,
                    help="bench-v1.1 `player` variant")
    ap.add_argument("--variant-config", default="configs/bench/v1.1.toml")
    ap.add_argument("--bench-v11", default="data/bench/v1.1")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="run with uncommitted changes; the run is marked unofficial")
    args = ap.parse_args(argv)
    require_hash_seed()
    state = check_clean(args.allow_dirty)
    cfg = load_config(args.config)
    manifest_path = Path(f"bench/v{cfg.version}/manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bench = Path(args.bench)
    if args.method in TRAINED and not args.checkpoint:
        raise SystemExit("--checkpoint is required for trained methods")
    args.role = resolve_role(args.layer, args.role, args.checkpoint)
    role = args.role
    method = method_registry()[args.method](args)
    variant = args.variant
    if variant != "standard" and method.task != "player":
        raise SystemExit("bench-v1.1 variants exist for `player` only")
    if variant != "standard" and args.layer == "practice":
        raise SystemExit("the practice exam has no bench-v1.1 variants")
    if usual_variant(variant) and args.layer != "dev":
        raise SystemExit(f"{variant} reads M_A's habit: dev layer only")
    checkpoint_meta = check_checkpoint_role(args.checkpoint, role) if args.checkpoint else None
    if args.layer == "practice":
        manifest_path = Path("bench/practice/manifest.json")
        root = Path(args.bench_practice)
        episodes = list_episodes(root, "practice", task=method.task, quick=args.quick)
        inputs = verify_practice_inputs(args.practice_config,
                                        json.loads(manifest_path.read_text(encoding="utf-8")),
                                        root, episodes, Path(f"bench/v{cfg.version}/manifest.json"))
    elif family(variant):
        manifest_path = Path(f"bench/v{load_variant_config(args.variant_config).version}"
                             "/manifest.json")
        root = Path(args.bench_v11)
        episodes = list_episodes(root, args.layer, task="player", scenario="cold",
                                 quick=args.quick, kind=family(variant))
        inputs = verify_variant_inputs(args.variant_config,
                                       json.loads(manifest_path.read_text(encoding="utf-8")),
                                       root, episodes, Path(f"bench/v{cfg.version}/manifest.json"))
    else:
        root = bench
        episodes = list_episodes(bench, args.layer, task=method.task, quick=args.quick)
        inputs = verify_inputs(args.config, manifest, bench, episodes)
    if inputs["missing_episodes"] and not args.quick:
        raise SystemExit(f"episodes missing from {root}: {inputs['missing_episodes']}")
    inputs["manifest_sha256"] = sha256_file(manifest_path)
    inputs["variant"] = describe(variant)

    slug = args.slug or args.method
    if variant != "standard" and not slug.endswith(variant):
        slug = f"{slug}-{variant}"
    run_dir = new_run_dir(args.runs, method.task, slug)
    (run_dir / "outputs").mkdir()
    (run_dir / "submissions").mkdir()
    write_run_meta(run_dir, vars(args), state)
    write_json(run_dir / "inputs.json", inputs)
    t0 = time.time()

    mask = None
    if getattr(method, "needs_training_data", False) or checkpoint_meta:
        _, corpus, mask = load_role(args.config, args.data, role, args.practice_config)
        if checkpoint_meta and checkpoint_meta.get("train_mask_sha256") != mask_fingerprint(mask):
            raise SystemExit("the weights were trained on a different split; retrain")
        if getattr(method, "needs_training_data", False):
            method.fit(corpus, mask)
        del corpus
    t_fit = time.time() - t0

    rows: list[dict[str, object]] = []
    for ep in episodes:
        inp = load_episode(ep)
        shown = apply_variant(inp, variant)  # what the method sees
        raw = predict_pools(method, shown)
        preds = to_predictions(method.task, raw)
        tag = ep.name.replace("/", "_")
        sub_path = run_dir / "submissions" / f"{tag}.csv"
        if method.task == "player":
            write_player_submission(sub_path, preds, inp.question_order())
        else:
            write_rank_submission(sub_path, preds, inp.question_order())
        np.savez_compressed(run_dir / "outputs" / f"{tag}.npz", **raw_arrays(method.task, raw))
        ep_rows = score_submission(ep, sub_path, shown)
        rows += ep_rows
        print(f"{ep.name}: {np.mean([r['score'] for r in ep_rows]):.4f}", flush=True)

    with open(run_dir / "scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    summary = {
        "run_id": run_dir.name, "method": args.method, "params": method.params(),
        "layer": args.layer, "role": role, "quick": args.quick, "variant": variant,
        "bench_version": (load_variant_config(args.variant_config).version
                          if family(variant) else
                          json.loads(manifest_path.read_text(encoding="utf-8"))["bench_version"]
                          if args.layer == "practice" else cfg.version),
        "official": not state["dirty"],
        "inputs_sha256": inputs_fingerprint(inputs["files"], variant),
        "train_fraction": None if mask is None else round(float(mask.mean()), 4),
        "seconds": {"fit": round(t_fit, 1), "total": round(time.time() - t0, 1)},
        "scores": summarize(rows, level_player_counts(bench)),
    }
    write_json(run_dir / "summary.json", summary)
    for scenario in SCENARIOS:
        s = summary["scores"].get(scenario)
        if s:
            print(f"{scenario}: {s['mean']:.4f} [{s['ci95'][0]:.4f}, {s['ci95'][1]:.4f}] "
                  f"by games {s['by_num_games']}")
    print(f"run dir {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
