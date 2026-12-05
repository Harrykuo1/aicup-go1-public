"""A model that reads a game as a sequence of Go tokens (``common.movetokens``).

A move's vector is the sum of its tokens' embeddings plus a small residual MLP; a reader (the
mean, or a transformer with ``--order none|rel|keep``) gives the game vector, trained with
``player.style``'s GE2E loss. Bench methods ``tokseq``, ``tokseq-ens`` and ``tokseq-lr``.

    PYTHONHASHSEED=0 uv run --locked python -m aicup_go.player.tokseq --role M_A --seed 0
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.bench.roles import load_role, mask_fingerprint
from aicup_go.common import movetokens as mt
from aicup_go.common.repro import derive_seed, require_hash_seed, seed_everything
from aicup_go.common.runs import check_clean, new_run_dir, sha256_file, write_json, write_run_meta
from aicup_go.player.seqstyle import Reader
from aicup_go.player.style import (
    EXAM_QUERY_SIZES,
    exam_loss,
    ge2e_loss,
    held_out,
    lr_factor,
    mixup_loss,
)

# reader "mean": the mean of the move vectors (no order); "transformer" with order "none" (the
# moves as a set), "rel" (a learned bias from the signed ply gap of every two moves) or "keep"
# (each move's ply embedded). zero_init 1: a transformer starts as exactly the mean reader.
DEFAULTS = {"fields": "shapes,events,rhythm,pos", "opp": 0, "moves": 192, "reader": "transformer",
            "order": "keep", "dim": 128, "layers": 4, "heads": 4, "mlp": 1, "zero_init": 1,
            "players": 64, "games": 4, "steps": 20_000, "lr": 1e-3, "weight_decay": 1e-4,
            "warmup": 1000, "clip": 1.0, "ema": 0.999, "field_drop": 0.0, "colors": "both",
            "val_players": 0.05, "min_count": 5, "cap": 65_533, "vocab_games": 100_000}
ARCH = ("fields", "opp", "moves", "reader", "order", "dim", "layers", "heads", "mlp",
        "zero_init", "colors", "field_drop")
READERS = ("mean", "transformer")
ORDERS = ("keep", "none", "rel")
COLORS = ("both", "B")
CHECKPOINTS = (0.25, 0.5)
CACHE_VERSION = 2


class TokSeqNet(nn.Module):
    def __init__(self, cfg: dict, sizes: Sequence[int]) -> None:
        super().__init__()
        d = cfg["dim"]
        self.embed = nn.ModuleList(nn.Embedding(n, d, padding_idx=mt.PAD) for n in sizes)
        for e in self.embed:
            nn.init.normal_(e.weight, std=0.02)
            with torch.no_grad():
                e.weight[mt.PAD].zero_()
        self.norm = nn.LayerNorm(d)
        self.mlp = nn.ModuleList(nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(),
                                               nn.Linear(4 * d, d)) for _ in range(cfg["mlp"]))
        # "none" keeps the ply embedding, with every ply 0
        self.reader = Reader({**cfg, "position": "rel" if cfg["order"] == "rel" else "abs"})
        self.use_ply = cfg["order"] != "none"
        self.field_drop = float(cfg.get("field_drop", 0.0))
        # a learned weight per game phase, exp(w[phase]) for each own move in the game
        # vector's average (w = 0: the plain mean); only in the config when on
        self.phase_weight = bool(cfg.get("phase_weight", 0))
        if self.phase_weight:
            fields = mt.fields_of(cfg["fields"], bool(cfg["opp"]))
            if "phase" not in fields:
                raise ValueError("phase_weight needs the phase field (the pos group)")
            self.phase_col = fields.index("phase")
            self.phase_w = nn.Parameter(torch.zeros(sizes[self.phase_col]))

    def own_weights(self, tok: torch.Tensor, mask: torch.Tensor, own: torch.Tensor
                    ) -> torch.Tensor:
        """``(B, K, 1)`` float32: each row's weight in the game vector (``phase_weight`` on)."""
        m = (mask & own).unsqueeze(-1).float()
        return m * self.phase_w[tok[..., self.phase_col]].exp().unsqueeze(-1)

    def moves(self, tok: torch.Tensor) -> torch.Tensor:
        """``(..., F)`` token ids -> ``(..., dim)`` move vectors. In training, ``field_drop`` sets
        each token to padding (a zero vector) at random."""
        if self.training and self.field_drop > 0:
            tok = tok.masked_fill(torch.rand(tok.shape, device=tok.device) < self.field_drop,
                                  mt.PAD)
        v = self.embed[0](tok[..., 0])
        for f in range(1, len(self.embed)):
            v = v + self.embed[f](tok[..., f])
        v = self.norm(v)
        for block in self.mlp:
            v = v + block(v)
        return v

    def outputs(self, tok: torch.Tensor, ply: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``(B, K, dim)``: the reader's output at every row."""
        pos = ply if self.use_ply else torch.zeros_like(ply)
        return self.reader.tokens(self.moves(tok), pos, mask)

    def forward(self, tok: torch.Tensor, ply: torch.Tensor, mask: torch.Tensor,
                own: torch.Tensor) -> torch.Tensor:
        """``tok`` ``(B, K, F)``, ``ply``/``mask``/``own`` ``(B, K)`` -> ``(B, dim)``: the mean
        output at the player's own moves."""
        t = self.outputs(tok, ply, mask)
        if self.phase_weight:  # the weighted mean (float32)
            w = self.own_weights(tok, mask, own)
            return (t.float() * w).sum(1) / w.sum(1).clamp(min=1e-12)
        m = (mask & own).unsqueeze(-1).to(t.dtype)
        return (t * m).sum(1) / m.sum(1).clamp(min=1)


def simulate_handicap(ply: np.ndarray, ids: np.ndarray) -> None:
    """A handicap view, in place, on one game's own-move table of a player who had White:
    Black's first stone is taken as a stone set before the game, so White moves first. The stone
    stays on the board, so the shapes are unchanged; the plies move back one (and the phase with
    them), and White's first move gets the rhythm tokens of a first move (no move before it), as
    Black's first move has."""
    from aicup_go.player import rhythm

    ply -= 1
    ids[:, mt.COL["phase"]] = 2 + np.minimum(np.maximum(ply, 0) // mt.PHASE_PLIES,
                                             mt.PHASES - 1)
    if len(ply) and ply[0] == 0:
        ids[0, mt.COL["I"]] = 2 + rhythm.TOK["I:none:quiet:-"]
        ids[0, mt.COL["R"]] = 2 + rhythm.TOK["R:-:-:-"]


class Corpus:
    """Token tables of many games, concatenated: ``ids`` ``(N, len(FIELDS))`` uint16, ``ply``
    ``(N,)``, game ``g`` in rows ``offsets[g]:offsets[g + 1]``."""

    def __init__(self, ids: np.ndarray, ply: np.ndarray, offsets: np.ndarray) -> None:
        self.ids, self.ply, self.offsets = ids, ply, offsets

    @classmethod
    def build(cls, parts) -> Corpus:
        ids, ply, sizes = [], [], []
        for p, x in parts:
            ply.append(p)
            ids.append(x)
            sizes.append(len(p))
        offsets = np.zeros(len(sizes) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(sizes)
        return cls(np.concatenate(ids) if ids else np.zeros((0, len(mt.FIELDS)), np.uint16),
                   np.concatenate(ply) if ply else np.zeros(0, np.int16), offsets)

    def own_counts(self) -> np.ndarray:
        own = (self.ids[:, mt.COL["side"]] == 2).astype(np.int64)
        c = np.concatenate([[0], np.cumsum(own)])
        return c[self.offsets[1:]] - c[self.offsets[:-1]]


def window(corpus: Corpus, g: int, cols: np.ndarray, k: int, start: int
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rows ``start:start + k`` of game ``g`` (padded): ``(tok (k, F), ply, mask, own)``."""
    a = int(corpus.offsets[g]) + start
    b = min(a + k, int(corpus.offsets[g + 1]))
    m = b - a
    tok = np.zeros((k, len(cols)), np.int64)
    ply = np.zeros(k, np.int64)
    tok[:m] = corpus.ids[a:b][:, cols]
    ply[:m] = corpus.ply[a:b]
    mask = np.arange(k) < m
    own = np.zeros(k, bool)
    own[:m] = corpus.ids[a:b, mt.COL["side"]] == 2
    return tok, ply, mask, own


class Batches:
    """GE2E batches: ``players`` distinct players (all of them when there are fewer, as for a
    small held-out set), ``games`` games each, one ``run`` window per game; as tensors ``tok``
    ``(P, G, K, F)`` and ``ply``/``mask``/``own`` ``(P, G, K)``."""

    def __init__(self, corpus: Corpus, groups: list[np.ndarray], cols: np.ndarray, cfg: dict,
                 same_level: float = 0.0, levels: np.ndarray | None = None,
                 level_rng: np.random.Generator | None = None, colour_hard: float = 0.0,
                 white: np.ndarray | None = None, colour_rng: np.random.Generator | None = None,
                 refs: int = 0) -> None:
        """Both off by default (the draws are then the plain ones, bit for bit):
        ``same_level`` p: a step's players are, with probability p, of one level
        (``kg_head.same_level_draw`` on ``levels``, each group's level; its own ``level_rng``).
        ``colour_hard`` p (the exam shape, ``refs`` reference games first): each player, with
        probability p, gets five query games of one colour X (Black or White, even odds) and at
        most three of X among the references (``white``: each table row's colour; draws from
        ``colour_rng``); the plain draw when the player has too few games of a colour."""
        self.corpus, self.groups, self.cols, self.cfg = corpus, groups, cols, cfg
        self.sizes = np.diff(corpus.offsets)
        self.same_level, self.levels, self.level_rng = float(same_level), levels, level_rng
        self.colour_hard, self.white, self.colour_rng = float(colour_hard), white, colour_rng
        self.refs = int(refs)
        if self.same_level and (levels is None or level_rng is None):
            raise ValueError("same_level needs levels and level_rng")
        if self.colour_hard and (white is None or colour_rng is None or not 0 < refs < cfg["games"]):
            raise ValueError("colour_hard needs white, colour_rng and the exam shape's refs")

    def hard_colour_games(self, j: int) -> np.ndarray | None:
        """Player ``j``'s games for a colour-hard draw (references first, then the queries), or
        None when he has too few games of a colour."""
        r = self.colour_rng
        grp, q = self.groups[j], self.cfg["games"] - self.refs
        x = int(r.integers(2))  # 1 = White
        xs, others = grp[self.white[grp] == x], grp[self.white[grp] != x]
        if len(xs) < q or len(others) + min(3, len(xs) - q) < self.refs:
            return None
        query = r.choice(xs, q, replace=False)
        refs, n_x = [], 0
        for g in r.permutation(np.concatenate([np.setdiff1d(xs, query), others])):
            if self.white[g] == x:
                if n_x == 3:
                    continue
                n_x += 1
            refs.append(g)
            if len(refs) == self.refs:
                break
        return np.concatenate([np.array(refs, dtype=grp.dtype), query])

    def batch(self, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        c = self.cfg
        p, g, k = min(c["players"], len(self.groups)), c["games"], c["moves"]
        tok = np.zeros((p, g, k, len(self.cols)), np.int64)
        ply = np.zeros((p, g, k), np.int64)
        mask = np.zeros((p, g, k), bool)
        own = np.zeros((p, g, k), bool)
        if self.same_level and self.level_rng.random() < self.same_level:
            from aicup_go.player.kg_head import same_level_draw

            chosen = same_level_draw(self.level_rng, np.arange(len(self.groups)), self.levels, p)
        else:
            chosen = rng.choice(len(self.groups), p, replace=False)
        self.last: list[tuple[int, np.ndarray]] = []  # the draw (group, its games), for checks
        for i, j in enumerate(chosen):
            picks = None
            if self.colour_hard and self.colour_rng.random() < self.colour_hard:
                picks = self.hard_colour_games(int(j))
            if picks is None:
                picks = rng.choice(self.groups[j], g, replace=False)
            self.last.append((int(j), picks))
            for gi, r in enumerate(picks):
                n = int(self.sizes[r])
                start = int(rng.integers(0, n - k + 1)) if n > k else 0
                tok[i, gi], ply[i, gi], mask[i, gi], own[i, gi] = window(
                    self.corpus, int(r), self.cols, k, start)
        return {"tok": torch.from_numpy(tok), "ply": torch.from_numpy(ply),
                "mask": torch.from_numpy(mask), "own": torch.from_numpy(own)}


def game_vectors(model: TokSeqNet, batch: dict[str, torch.Tensor], device: torch.device
                 ) -> torch.Tensor:
    """Normalised game vectors ``(P, G, dim)`` of a training batch."""
    p, g, k = batch["mask"].shape

    def flat(x):
        return x.to(device, non_blocking=True).reshape(p * g, k, *x.shape[3:])

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        v = model(flat(batch["tok"]), flat(batch["ply"]), flat(batch["mask"]), flat(batch["own"]))
    return F.normalize(v.float().reshape(p, g, -1), dim=-1)


def extractor_fingerprint() -> str:
    """SHA-256 (16 hex digits) of the source of every module that makes the token tables, so a
    changed tokenizer never reads an old cache."""
    from aicup_go.common import board, local, moves, shapes
    from aicup_go.player import events, rhythm

    h = hashlib.sha256()
    for m in (mt, shapes, local, events, rhythm, board, moves):
        h.update(Path(m.__file__).read_bytes())
    return h.hexdigest()[:16]


def cache_dir(root: str | Path, role: str, mask_sha: str, cfg: dict) -> Path:
    spec = {"version": CACHE_VERSION, "role": role, "mask": mask_sha, "opp": cfg["opp"],
            "min_count": cfg["min_count"], "cap": cfg["cap"], "vocab_games": cfg["vocab_games"],
            "val_players": cfg["val_players"], "extractors": extractor_fingerprint()}
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
    return Path(root) / f"{role}-{key}"


def training_tables(corpus, mask: np.ndarray, cfg: dict, role: str, mask_sha: str, root: str,
                    processes: int) -> tuple[Path, mt.Vocab, np.ndarray, Corpus]:
    """The role's training games as token tables (built once, then read from the cache): the
    cache directory, the vocabulary, the corpus rows and their tables."""
    d = cache_dir(root, role, mask_sha, cfg)
    if (d / "done.json").exists():
        v = np.load(d / "vocab.npz")
        vocab = {f: v[f] for f in mt.SHAPE_FIELDS}
        return d, vocab, np.load(d / "rows.npy"), Corpus(
            np.load(d / "ids.npy"), np.load(d / "ply.npy"), np.load(d / "offsets.npy"))
    t0 = time.time()
    rows = np.flatnonzero(mask)
    train_rows = [int(r) for r in rows
                  if not held_out(corpus.player_id[r], cfg["val_players"])]
    rng = np.random.default_rng(derive_seed(0, "tokseq-vocab"))
    sample = np.sort(rng.choice(train_rows, min(cfg["vocab_games"], len(train_rows)),
                                replace=False))
    hashes = mt.shape_hashes([(corpus.sgf[r], corpus.color[r]) for r in sample],
                             bool(cfg["opp"]), processes)
    vocab = mt.build_vocab(hashes, cfg["min_count"], cfg["cap"])
    del hashes
    print(f"vocabulary from {len(sample)} games ({(time.time() - t0) / 60:.1f} min): "
          + ", ".join(f"{f} {len(vocab[f])}" for f in mt.SHAPE_FIELDS), flush=True)
    tabs = Corpus.build(mt.tables([(corpus.sgf[r], corpus.color[r]) for r in rows], vocab,
                                  bool(cfg["opp"]), processes))
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "vocab.npz", **vocab)
    np.save(d / "rows.npy", rows)
    np.save(d / "ids.npy", tabs.ids)
    np.save(d / "ply.npy", tabs.ply)
    np.save(d / "offsets.npy", tabs.offsets)
    write_json(d / "done.json", {"role": role, "train_mask_sha256": mask_sha, "games": len(rows),
                                 "extractors": extractor_fingerprint(),
                                 "moves": len(tabs.ply), "vocab_sample": len(sample),
                                 "minutes": (time.time() - t0) / 60,
                                 "vocab": {f: len(vocab[f]) for f in mt.SHAPE_FIELDS}})
    print(f"token tables of {len(rows)} games, {len(tabs.ply)} rows "
          f"({(time.time() - t0) / 60:.1f} min) -> {d}", flush=True)
    return d, vocab, rows, tabs


def groups_of(corpus, rows: np.ndarray, own: np.ndarray, cfg: dict, shuffle: bool, seed: int
              ) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Training and held-out groups of table indices: one per player with at least ``games``
    games that have own moves (held out by ``player.style``'s hash; with ``colors`` B, black
    games only).
    ``shuffle`` deals the games out again at random, keeping the group sizes: the negative
    control."""
    black = cfg.get("colors", "both") == "B"
    by_player: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        if own[i] > 0 and (not black or corpus.color[r] == "B"):
            by_player[corpus.player_id[r]].append(i)
    train, val = [], []
    for pid in sorted(by_player):
        if len(by_player[pid]) >= cfg["games"]:
            (val if held_out(pid, cfg["val_players"]) else train).append(
                np.array(by_player[pid]))
    if shuffle:
        rng = np.random.default_rng(derive_seed(seed, "tokseq-shuffle"))
        idx = rng.permutation(np.concatenate(train))
        train = np.split(idx, np.cumsum([len(g) for g in train])[:-1])
    return train, val


LEVELS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")  # as bench.scoring.LEVELS


def group_level(corpus, rows: np.ndarray, group: np.ndarray) -> int:
    """A player's level for ``--same-level``: the commonest level of his games
    (``Counter.most_common``), as an index of ``LEVELS``. Only the draw reads it."""
    from collections import Counter

    top = Counter(corpus.level[int(rows[i])] for i in group).most_common(1)[0][0]
    return LEVELS.index(top)


def columns(cfg: dict) -> np.ndarray:
    return np.array([mt.COL[f] for f in mt.fields_of(cfg["fields"], bool(cfg["opp"]))])


def vocab_tensors(vocab: mt.Vocab) -> dict[str, torch.Tensor]:
    return {f: torch.from_numpy(np.asarray(vocab[f], dtype=np.int64)) for f in mt.SHAPE_FIELDS}


def run_identity(args: argparse.Namespace, mask_sha: str, cache: Path) -> dict:
    """What a resumed run must share with the run it continues."""
    return {"role": args.role, "seed": args.seed, "shuffle_players": args.shuffle_players,
            "config_file": str(args.config), "data": str(args.data),
            "train_mask_sha256": mask_sha, "planned_steps": args.steps, "token_cache": cache.name}


def train(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="train the Go-token sequence model")
    ap.add_argument("--role", default="M_A")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="e0032")
    ap.add_argument("--shuffle-players", action="store_true", help="negative control")
    ap.add_argument("--config", default="configs/bench/v1.toml")
    ap.add_argument("--data", default="data/raw/v1.0/training")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--cache", default="data/cache/tokseq")
    ap.add_argument("--processes", type=int, default=16)
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    ap.add_argument("--loss", choices=("ge2e", "exam"), default="ge2e",
                    help="exam: the added set's shape (--refs reference games, then 1, 2, 3 "
                         "or 5 query games a player) plus GE2E; --games must be refs + 5")
    ap.add_argument("--refs", type=int, default=10, help="reference games a player (--loss exam)")
    ap.add_argument("--mixup", type=float, default=0.0,
                    help="mixup between players: Beta(a, a) mixes of two players' game vectors "
                         "with soft targets, added to the loss; 0 = off. Its draws come from their "
                         "own generator, so the batches are those of the same run without it")
    ap.add_argument("--handicap-sim", action="store_true",
                    help="a handicap view: games of a White player read as if "
                         "Black's first stone were set before the game (training and inference)")
    ap.add_argument("--same-level", type=float, default=0.0,
                    help="with this probability a step's players are of one level "
                         "(kg_head.same_level_draw; a player's level = the commonest level of his "
                         "training games, only for the draw); 0 = off (the plain draws)")
    ap.add_argument("--colour-hard", type=float, default=0.0,
                    help="--loss exam: with this probability a player's five query "
                         "games are of one colour X (Black or White, even odds) and at most three "
                         "of his references are X; the plain draw when a colour has too few "
                         "games; 0 = off")
    ap.add_argument("--phase-weight", type=int, choices=(0, 1), default=0,
                    help="a learned weight exp(w[phase]) per own move in the game "
                         "vector's average (w starts at 0 = the plain mean); needs the pos fields")
    ap.add_argument("--stop-frac", type=float, default=1.0,
                    help="stop at this share of the planned steps (a checkpoint share)")
    ap.add_argument("--resume", default="", help="a checkpoint of this trainer to continue")
    ap.add_argument("--build-only", action="store_true", help="build the token cache and stop")
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args(argv)
    require_hash_seed()
    state = check_clean(args.allow_dirty)
    cfg = {k: getattr(args, k) for k in DEFAULTS}
    if args.loss == "exam":  # only then in the config, so GE2E runs keep their saved config
        if args.games != args.refs + max(EXAM_QUERY_SIZES):
            raise SystemExit(f"--loss exam: --games must be --refs + {max(EXAM_QUERY_SIZES)}")
        cfg["loss"], cfg["refs"] = "exam", args.refs
    if args.mixup < 0:
        raise SystemExit("--mixup must be >= 0")
    if args.mixup > 0:  # likewise only then in the config
        cfg["mixup"] = args.mixup
    if args.handicap_sim:  # likewise
        if cfg["opp"]:
            raise SystemExit("--handicap-sim reads own moves only (--opp 0)")
        cfg["handicap_sim"] = True
    if args.same_level:  # likewise only then in the config
        if not 0 < args.same_level <= 1:
            raise SystemExit("--same-level must be in (0, 1]")
        cfg["same_level"] = args.same_level
    if args.colour_hard:  # likewise
        if not 0 < args.colour_hard <= 1 or args.loss != "exam" or cfg["colors"] != "both":
            raise SystemExit("--colour-hard (0, 1] needs --loss exam and --colors both")
        cfg["colour_hard"] = args.colour_hard
    if args.phase_weight:  # likewise
        if "phase" not in mt.fields_of(cfg["fields"], bool(cfg["opp"])):
            raise SystemExit("--phase-weight needs the phase field (--fields with pos)")
        cfg["phase_weight"] = 1
    if cfg["reader"] not in READERS or cfg["order"] not in ORDERS or cfg["colors"] not in COLORS:
        raise SystemExit(f"--reader in {READERS}, --order in {ORDERS}, --colors in {COLORS}")
    if args.stop_frac not in (*CHECKPOINTS, 1.0):
        raise SystemExit(f"--stop-frac must be one of {(*CHECKPOINTS, 1.0)}")
    if not 0 < cfg["cap"] <= 65_533:
        raise SystemExit("--cap must be in 1..65533 (ids are stored as uint16)")
    if args.steps < 0:
        raise SystemExit("--steps must be >= 0 (0 saves the untrained network)")
    resume = torch.load(args.resume, map_location="cpu") if args.resume else None
    if resume is not None and resume.get("config") != cfg:
        raise SystemExit("--resume: the checkpoint was trained with other settings")
    cols = columns(cfg)

    _, corpus, mask = load_role(args.config, args.data, args.role)
    mask_sha = mask_fingerprint(mask)
    cdir, vocab, rows, tabs = training_tables(corpus, mask, cfg, args.role, mask_sha, args.cache,
                                              args.processes)
    if args.build_only:
        return 0
    identity = run_identity(args, mask_sha, cdir)
    if resume is not None and resume.get("identity") != identity:
        raise SystemExit("--resume: the checkpoint belongs to another role, seed, data, cache or "
                         f"control setting ({resume.get('identity')} vs {identity})")
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if cfg.get("handicap_sim"):  # in memory only; the cache keeps the plain tables
        for g in np.flatnonzero(np.array([corpus.color[r] == "W" for r in rows], dtype=bool)):
            a, b = int(tabs.offsets[g]), int(tabs.offsets[g + 1])
            simulate_handicap(tabs.ply[a:b], tabs.ids[a:b])
    groups, val_groups = groups_of(corpus, rows, tabs.own_counts(), cfg, args.shuffle_players,
                                   args.seed)
    levels = white = None
    if cfg.get("same_level"):  # each training group's level (its games' commonest)
        levels = np.array([group_level(corpus, rows, grp) for grp in groups], dtype=np.int64)
        print("same-level: players per level " + ", ".join(
            f"{LEVELS[v]} {n}" for v, n in zip(*np.unique(levels, return_counts=True))), flush=True)
    if cfg.get("colour_hard"):  # each table row's colour (1 = White)
        white = np.array([corpus.color[r] == "W" for r in rows], dtype=np.int8)
    del corpus
    run = new_run_dir(args.runs, "player", f"{args.name}-{args.role}-s{args.seed}")
    write_run_meta(run, vars(args), state)
    sizes = mt.sizes_of(vocab)
    fields = mt.fields_of(cfg["fields"], bool(cfg["opp"]))
    print(f"{len(groups)} training players, {len(val_groups)} held out; fields {fields}",
          flush=True)
    model = TokSeqNet(cfg, [sizes[f] for f in fields]).to(device)
    log_scale = nn.Parameter(torch.tensor(math.log(10.0), device=device))
    opt = torch.optim.AdamW([{"params": model.parameters(), "weight_decay": args.weight_decay},
                             {"params": [log_scale], "weight_decay": 0.0}], lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_factor(s, args.steps, args.warmup))
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema), use_buffers=True)
    # the two draws' own streams (unused, and the batches unchanged, when off)
    level_rng = np.random.default_rng(derive_seed(args.seed, "tokseq-same-level"))
    colour_rng = np.random.default_rng(derive_seed(args.seed, "tokseq-colour-hard"))
    data = Batches(tabs, groups, cols, cfg, same_level=cfg.get("same_level", 0.0), levels=levels,
                   level_rng=level_rng, colour_hard=cfg.get("colour_hard", 0.0), white=white,
                   colour_rng=colour_rng, refs=cfg.get("refs", 0))
    val_rng = np.random.default_rng(derive_seed(0, "tokseq-val-batches"))
    val_data = Batches(tabs, val_groups, cols, cfg)
    val_batches = [val_data.batch(val_rng) for _ in range(8)]
    rng = np.random.default_rng(derive_seed(args.seed, "tokseq-batches"))
    mix_rng = np.random.default_rng(derive_seed(args.seed, "tokseq-mixup"))  # --mixup's draws
    history: list[dict] = []
    start = 0
    if resume is not None:
        model.load_state_dict(resume["raw_state_dict"])
        ema.load_state_dict(resume["ema"])
        with torch.no_grad():
            log_scale.copy_(resume["log_scale"].to(device))
        opt.load_state_dict(resume["optimizer"])
        sched.load_state_dict(resume["scheduler"])
        rng.bit_generator.state = json.loads(resume["rng"])  # the same data stream continues
        if "mix_rng" in resume:
            mix_rng.bit_generator.state = json.loads(resume["mix_rng"])
        if "level_rng" in resume:
            level_rng.bit_generator.state = json.loads(resume["level_rng"])
        if "colour_rng" in resume:
            colour_rng.bit_generator.state = json.loads(resume["colour_rng"])
        torch.set_rng_state(resume["torch_rng"])  # and the same token dropout
        if device.type == "cuda" and resume["cuda_rng"]:
            torch.cuda.set_rng_state_all(resume["cuda_rng"])
        history, start = list(resume["history"]), int(resume["step"])

    def validate() -> dict[str, float]:
        """Held-out players, with the EMA weights (what is saved) and the current weights."""
        row = {}
        for tag, net in (("val", ema), ("val_raw", model)):
            net.eval()
            with torch.no_grad():
                out = [ge2e_loss(game_vectors(net, b, device), log_scale.exp())
                       for b in val_batches]
            net.train()
            row[f"{tag}_loss"] = float(np.mean([o[0].item() for o in out]))
            row[f"{tag}_acc"] = float(np.mean([o[1].item() for o in out]))
        return row

    def checkpoint(step: int, full: bool) -> dict:
        """The weights (EMA and current) and, with ``full``, the whole training state."""
        out = {"config": cfg, "fields": list(fields), "vocab": vocab_tensors(vocab),
               "state_dict": ema.module.state_dict(), "raw_state_dict": model.state_dict(),
               "step": step}
        if full:
            out.update({"identity": identity, "ema": ema.state_dict(),
                        "log_scale": log_scale.detach().cpu(), "optimizer": opt.state_dict(),
                        "scheduler": sched.state_dict(),
                        "rng": json.dumps(rng.bit_generator.state), "history": history,
                        **({"mix_rng": json.dumps(mix_rng.bit_generator.state)}
                           if cfg.get("mixup", 0) > 0 else {}),
                        **({"level_rng": json.dumps(level_rng.bit_generator.state)}
                           if cfg.get("same_level") else {}),
                        **({"colour_rng": json.dumps(colour_rng.bit_generator.state)}
                           if cfg.get("colour_hard") else {}),
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": (torch.cuda.get_rng_state_all() if device.type == "cuda"
                                     else [])})
        return out

    t0 = time.time()
    loss_sum, acc_sum, n = 0.0, 0.0, 0
    stop = round(args.steps * args.stop_frac)
    marks = {round(args.steps * f) for f in CHECKPOINTS}
    saved = {}

    def log(step: int) -> None:
        nonlocal loss_sum, acc_sum, n
        row = {"step": step, "loss": loss_sum / n if n else float("nan"),
               "acc": acc_sum / n if n else float("nan"),
               "scale": float(log_scale.detach().exp()), "minutes": (time.time() - t0) / 60,
               **validate()}
        history.append(row)
        print("  " + " ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                              for k, v in row.items()), flush=True)
        loss_sum, acc_sum, n = 0.0, 0.0, 0

    model.train()
    for step in range(start + 1, stop + 1):
        e = game_vectors(model, data.batch(rng), device)
        if cfg.get("loss") == "exam":
            loss, acc = exam_loss(e, log_scale.exp(), cfg["refs"])
            loss = loss + ge2e_loss(e, log_scale.exp())[0]
        else:
            loss, acc = ge2e_loss(e, log_scale.exp())
        if cfg.get("mixup", 0) > 0:
            lam = torch.from_numpy(mix_rng.beta(cfg["mixup"], cfg["mixup"], e.shape[0])
                                   .astype(np.float32)).to(device)
            perm = torch.from_numpy(mix_rng.permutation(e.shape[0])).to(device)
            loss = loss + mixup_loss(e, log_scale.exp(), lam, perm)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        sched.step()
        ema.update_parameters(model)
        loss_sum, acc_sum, n = loss_sum + loss.item(), acc_sum + acc.item(), n + 1
        if step % args.log_every == 0 or step == stop or step in marks:
            log(step)
        if (step in marks or step == stop) and step < args.steps:  # resumable states
            path = run / f"checkpoint_{step / args.steps:g}.pth"
            torch.save(checkpoint(step, True), path)
            saved[path.name] = sha256_file(path)
    if not history or history[-1]["step"] != stop:  # --steps 0, or nothing left to resume
        log(stop)
    ckpt = run / "final_model.pth"
    torch.save(checkpoint(stop, False), ckpt)
    with open(run / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(history)
    write_json(run / "summary.json", {
        "run_id": run.name, "task": "player", "method": args.name, "role": args.role,
        "train_mask_sha256": mask_sha, "seed": args.seed, "config": cfg, "fields": list(fields),
        "shuffle_players": args.shuffle_players, "players": len(groups),
        "held_out_players": len(val_groups), "planned_steps": args.steps, "steps": stop,
        "identity": identity, "resumed_from": args.resume or None,
        "token_cache": str(cdir), "vocab": {f: len(vocab[f]) for f in mt.SHAPE_FIELDS},
        "final": history[-1], "minutes": (time.time() - t0) / 60,
        "checkpoints": {ckpt.name: sha256_file(ckpt), **saved}})
    print(f"run dir {run}")
    return 0


class TokSeqPlayer:
    """Bench predictor (method ``tokseq``). Game vectors are cached. ``raw``: the current (not
    the EMA) weights of a short run. Checks that leave the weights alone:

    - ``scramble``: rows are put in a random order (fixed per game) at the same positions, so an
      order-reading model loses the order. ``"chunk"`` (or ``True``) mixes the rows of each chunk
      of ``moves``; ``"phase"`` mixes only rows of the same ``phase`` and side within a
      chunk, so no row lands at a ply its ``phase`` contradicts. A model with ``--order none``
      or the mean reader must not change.
    - ``shuffle_refs``: the reference games are dealt out to the candidates at random
      (fixed per pool), keeping each candidate's number of games: the zero point of the score."""

    task = "player"
    SCRAMBLES = (False, True, "chunk", "phase")

    def __init__(self, checkpoint: str, processes: int = 8, batch: int = 1024,
                 raw: bool = False, scramble: bool | str = False,
                 shuffle_refs: bool = False) -> None:
        if scramble not in self.SCRAMBLES:
            raise ValueError(f"scramble must be one of {self.SCRAMBLES}")
        self.checkpoint, self.processes, self.batch = checkpoint, int(processes), int(batch)
        self.raw, self.shuffle_refs = bool(raw), bool(shuffle_refs)
        self.scramble = "chunk" if scramble is True else scramble
        ck = torch.load(checkpoint, map_location="cpu")
        self.cfg, self.fields = ck["config"], tuple(ck["fields"])
        self.vocab = {f: ck["vocab"][f].numpy() for f in mt.SHAPE_FIELDS}
        sizes = mt.sizes_of(self.vocab)
        self.cols = np.array([mt.COL[f] for f in self.fields])
        self.name = "tokseq"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = TokSeqNet(self.cfg, [sizes[f] for f in self.fields])
        self.model.load_state_dict(ck["raw_state_dict" if raw else "state_dict"])
        self.model.eval().to(self.device)
        self.cache: dict[tuple[str, str], np.ndarray] = {}

    def params(self) -> dict[str, object]:
        return {"checkpoint": self.checkpoint, "checkpoint_sha256": sha256_file(self.checkpoint),
                "raw": self.raw, "scramble": self.scramble, "shuffle_refs": self.shuffle_refs,
                **{k: self.cfg.get(k) for k in ARCH}}

    def _scrambled(self, sgf: str, ids: np.ndarray) -> np.ndarray:
        """The rows of each chunk of ``moves`` (as ``vectors`` reads them) in a random order: all
        of them (``"chunk"``) or within each ``phase`` and side (``"phase"``)."""
        seed = int.from_bytes(hashlib.blake2b(sgf.encode(), digest_size=8).digest(), "little")
        rng, k = np.random.default_rng(seed), self.cfg["moves"]
        order = np.arange(len(ids))
        for a in range(0, len(ids), k):
            idx = np.arange(a, min(a + k, len(ids)))
            if self.scramble == "chunk":
                order[idx] = a + rng.permutation(len(idx))
                continue
            keys = ids[idx, mt.COL["phase"]].astype(np.int64) * 4 + ids[idx, mt.COL["side"]]
            for key in np.unique(keys):
                g = idx[keys == key]
                order[g] = g[rng.permutation(len(g))]
        return ids[order]

    def vectors(self, games: list[tuple[np.ndarray, np.ndarray]]) -> list[np.ndarray]:
        """Normalised game vectors of token tables ``(ply, ids)``: consecutive chunks of
        ``moves`` rows; the mean output over the game's own moves."""
        k = self.cfg["moves"]
        corpus = Corpus.build(games)
        sizes = np.diff(corpus.offsets)
        chunks = [(g, a) for g in range(len(games)) for a in range(0, int(sizes[g]), k)]
        acc = np.zeros((len(games), self.cfg["dim"]))
        cnt = np.zeros(len(games))
        with torch.no_grad():
            for i in range(0, len(chunks), self.batch):
                part = chunks[i:i + self.batch]
                w = [window(corpus, g, self.cols, k, a) for g, a in part]
                tok, ply, mask, own = (torch.from_numpy(np.stack(x)).to(self.device)
                                       for x in zip(*w))
                t = self.model.outputs(tok, ply, mask).double()
                m = (mask & own).unsqueeze(-1).double()
                if self.model.phase_weight:  # sums of w * t and of w over the chunks
                    m = self.model.own_weights(tok, mask, own).double()
                s = (t * m).sum(1).cpu().numpy()
                c = m.sum((1, 2)).cpu().numpy()
                for (g, _), si, ci in zip(part, s, c):
                    acc[g] += si
                    cnt[g] += ci
        out = []
        for a, c in zip(acc, cnt):
            v = a / c if c else np.zeros(self.cfg["dim"])
            out.append(v / max(np.linalg.norm(v), 1e-12))
        return out

    def _embed_games(self, jobs: list[tuple[str, str]]) -> None:
        todo = sorted({j for j in jobs if j not in self.cache})
        tabs = []
        for (s, colour), (ply, ids) in zip(todo, mt.tables(todo, self.vocab, bool(self.cfg["opp"]),
                                                           self.processes)):
            if self.cfg.get("handicap_sim") and colour == "W":
                ply, ids = ply.copy(), ids.copy()
                simulate_handicap(ply, ids)
            tabs.append((ply, self._scrambled(s, ids) if self.scramble else ids))
        for i in range(0, len(todo), 4096):
            for job, vec in zip(todo[i:i + 4096], self.vectors(tabs[i:i + 4096])):
                self.cache[job] = vec

    def _set(self, jobs: list[tuple[str, str]]) -> np.ndarray:
        v = np.mean([self.cache[j] for j in jobs], axis=0)
        return v / max(np.linalg.norm(v), 1e-12)

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], list[str], np.ndarray]]:
        out = {}
        for pool, games in inp.candidates.items():
            qs = inp.questions[pool]
            self._embed_games([(g.sgf, g.color) for g in games]
                              + [(s, c) for q in qs for s, c in zip(q.sgfs, q.colors)])
            labels = [g.player_id for g in games]
            if self.shuffle_refs:
                rng = np.random.default_rng(derive_seed(0, "tokseq-shuffle-refs", pool))
                labels = [labels[i] for i in rng.permutation(len(labels))]
            by_cand: dict[str, list[tuple[str, str]]] = defaultdict(list)
            for g, label in zip(games, labels, strict=True):
                by_cand[label].append((g.sgf, g.color))
            cands = sorted(by_cand)
            cand_vec = np.stack([self._set(by_cand[c]) for c in cands])
            q_vec = np.stack([self._set(list(zip(q.sgfs, q.colors))) for q in qs])
            out[pool] = (cands, [q.question_id for q in qs], q_vec @ cand_vec.T)
        return out


class TokSeqEnsemble:
    """Bench predictor (method ``tokseq-ens``): several ``tokseq`` checkpoints read the same
    games; each one's scores are z-scored per question and the z-scores added, so every
    checkpoint counts the same. In a fusion the sum is z-scored again like any member.
    Checkpoints are loaded one at a time."""

    task = "player"

    def __init__(self, checkpoints: Sequence[str], processes: int = 8, batch: int = 1024) -> None:
        if len(checkpoints) < 2:
            raise ValueError("tokseq-ens averages two or more checkpoints")
        self.checkpoints = [str(c) for c in checkpoints]
        self.processes, self.batch = int(processes), int(batch)
        self.name = "tokseq-ens"

    def params(self) -> dict[str, object]:
        return {"checkpoints": self.checkpoints,
                "checkpoint_sha256": [sha256_file(c) for c in self.checkpoints]}

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], list[str], np.ndarray]]:
        from aicup_go.player.fusion import zscore_rows

        out: dict[str, tuple[list[str], list[str], np.ndarray]] = {}
        for c in self.checkpoints:
            m = TokSeqPlayer(c, processes=self.processes, batch=self.batch)
            res = m.predict(inp)
            del m
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            for pool, (cands, qids, s) in res.items():
                z = zscore_rows(s)
                if pool not in out:
                    out[pool] = (list(cands), list(qids), z)
                    continue
                if list(cands) != out[pool][0] or list(qids) != out[pool][1]:
                    raise ValueError(f"{c}: candidates or questions differ in pool {pool}")
                out[pool] = (out[pool][0], out[pool][1], out[pool][2] + z)
        return out


class TokSeqPoolLR:
    """Bench predictor (method ``tokseq-lr``): per pool, a logistic regression over the pool's
    candidates (one class each) fitted on their reference games, then each question read through
    it. A game's features are the unit game vectors of several ``tokseq`` checkpoints side by
    side; a question's score for a candidate is the sum over its games of the log probability.
    The fit is deterministic: lbfgs has no random draw, and the BLAS threads are held at
    ``threads`` so the sums run in one order."""

    task = "player"

    def __init__(self, checkpoints: Sequence[str], C: float = 10.0, max_iter: int = 500,
                 threads: int = 1, processes: int = 8, batch: int = 1024) -> None:
        if len(checkpoints) < 1:
            raise ValueError("tokseq-lr needs at least one checkpoint")
        self.checkpoints = [str(c) for c in checkpoints]
        self.C, self.max_iter, self.threads = float(C), int(max_iter), int(threads)
        self.processes, self.batch = int(processes), int(batch)
        self.name = "tokseq-lr"

    def params(self) -> dict[str, object]:
        return {"checkpoints": self.checkpoints,
                "checkpoint_sha256": [sha256_file(c) for c in self.checkpoints],
                "C": self.C, "max_iter": self.max_iter, "threads": self.threads}

    def features(self, inp: EpisodeInput) -> dict[tuple[str, str], np.ndarray]:
        """Every game of the episode (candidates and questions) as its features."""
        jobs = sorted({(g.sgf, g.color) for games in inp.candidates.values() for g in games}
                      | {(s, c) for qs in inp.questions.values() for q in qs
                         for s, c in zip(q.sgfs, q.colors)})
        parts: dict[tuple[str, str], list[np.ndarray]] = {j: [] for j in jobs}
        for c in self.checkpoints:
            m = TokSeqPlayer(c, processes=self.processes, batch=self.batch)
            m._embed_games(jobs)
            for j in jobs:
                parts[j].append(np.asarray(m.cache[j], dtype=np.float64))
            del m
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return {j: np.concatenate(v) for j, v in parts.items()}

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], list[str], np.ndarray]]:
        from sklearn.linear_model import LogisticRegression
        from threadpoolctl import threadpool_limits

        feat = self.features(inp)
        out: dict[str, tuple[list[str], list[str], np.ndarray]] = {}
        for pool, games in inp.candidates.items():
            cands = sorted({g.player_id for g in games})
            col = {c: i for i, c in enumerate(cands)}
            ordered = sorted(games, key=lambda g: (col[g.player_id], g.game_id))
            x = np.stack([feat[(g.sgf, g.color)] for g in ordered])
            y = np.array([col[g.player_id] for g in ordered])
            with threadpool_limits(limits=self.threads):
                clf = LogisticRegression(C=self.C, max_iter=self.max_iter)
                clf.fit(x, y)
                qs = inp.questions[pool]
                s = np.stack([clf.predict_log_proba(
                    np.stack([feat[(sg, c)] for sg, c in zip(q.sgfs, q.colors)])).sum(0)
                    for q in qs])
            if list(clf.classes_) != list(range(len(cands))):
                raise ValueError(f"tokseq-lr: classes out of order in pool {pool}")
            out[pool] = (cands, [q.question_id for q in qs], s)
        return out


if __name__ == "__main__":
    raise SystemExit(train())
