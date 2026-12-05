"""Per-level move network for `rank`: how players of each level move.

A shared ResNet reads the position before an own move (``common.windows`` minus the move plane);
ten level heads give P(move | position, level). Held-out players (``val_players``) give the
temperature T that turns a question's ten log-likelihood sums into level probabilities.

    PYTHONHASHSEED=0 uv run --locked python -m aicup_go.rank.levelnet --role M_A --seed 0
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import multiprocessing
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.bench.roles import PackedStrings, load_role, mask_fingerprint
from aicup_go.bench.scoring import LEVEL_INDEX, LEVELS
from aicup_go.common.moves import game_points
from aicup_go.common.repro import derive_seed, env_snapshot, require_hash_seed, seed_everything
from aicup_go.common.resume import (
    PAUSED,
    Checkpoint,
    add_arguments,
    batch_indices,
    check_resume,
    fingerprint,
    loader_generator,
    validate_arguments,
)
from aicup_go.common.runs import check_clean, new_run_dir, sha256_file, write_json, write_run_meta
from aicup_go.common.windows import PLANES, own_moves_in, style_windows, style_windows_job
from aicup_go.models.official import ResidualBlock
from aicup_go.player.style import lr_factor
from aicup_go.rank.levelnet_objectives import (
    NeighbourMix,
    OrdinalHeads,
    discriminative_loss,
    exclusion_loss,
    level_loglik,
    mask_history,
    span_mask,
)

N_LEVELS = len(LEVELS)
IN_PLANES = PLANES - 1  # the move plane is the answer
PASS_INDEX = 361
ALL = 1_000_000  # every ply
SIZES = (5, 10, 15, 20)
T_GRID = 10 ** np.linspace(-1, 3, 81)
DEFAULTS = {"games": 128, "moves": 8, "steps": 30_000, "lr": 1e-3, "weight_decay": 1e-4,
            "warmup": 1000, "ema": 0.999, "channels": 96, "blocks": 8, "workers": 12,
            "val_players": 0.05, "val_games": 20, "fold": -1, "folds": 5}


class LevelNet(nn.Module):
    """``(N, IN_PLANES, 19, 19)`` -> ``(N, levels, 362)`` move logits, one row per level."""

    def __init__(self, channels: int = 96, blocks: int = 8, levels: int = N_LEVELS) -> None:
        super().__init__()
        self.conv_in = nn.Conv2d(IN_PLANES, channels, 3, padding=1)
        self.bn_in = nn.BatchNorm2d(channels)
        self.layers = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])
        self.point = nn.Conv2d(channels, levels, 1)
        self.passes = nn.Linear(channels, levels)

    def trunk(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(F.relu(self.bn_in(self.conv_in(x))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.trunk(x)
        if hasattr(self, "ordinal"):  # ordinal heads while training (OrdinalHeads)
            return self.ordinal(h)
        return torch.cat([self.point(h).flatten(2), self.passes(h.mean(dim=(2, 3)))[:, :, None]],
                         dim=2)




def split_windows(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Input planes and the move played (index in the window's orientation; 361 = pass)."""
    move = w[:, IN_PLANES].reshape(len(w), -1)
    target = np.where(move.any(axis=1), move.argmax(axis=1), PASS_INDEX)
    return w[:, :IN_PLANES], target.astype(np.int64)


def held_out(pid: str, share: float) -> bool:
    h = hashlib.blake2b(f"rbnet-val|{pid}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") % 1000 < share * 1000


def noisy_levels(players: Sequence[str], level: dict[str, int], share: float, seed: int
                 ) -> dict[str, int]:
    """Label noise as a positive control: a hashed ``share`` of the training players gets a
    level one off (up or down at random; inward at D and 6D). Empty at 0."""
    if share <= 0:
        return {}
    out = {}
    for p in players:
        h = int.from_bytes(hashlib.blake2b(f"rbnet-noise|{seed}|{p}".encode(),
                                           digest_size=8).digest(), "little")
        if h % 10_000 < share * 10_000:
            step = 1 if (h // 10_000) % 2 else -1
            lv = level[p] + step
            out[p] = lv if 0 <= lv < N_LEVELS else level[p] - step
    return out


def fold_of(pid: str, folds: int) -> int:
    """A player's cross-fitting fold (a hash of the id)."""
    h = hashlib.blake2b(f"rbnet-fold|{pid}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") % folds


def is_held_out(pid: str, cfg: dict) -> bool:
    """A network's held-out players: a hashed share (``val_players``), or for cross-fitting
    (``fold`` >= 0) every player of that fold out of ``folds``. Checkpoints
    from before the fold option have no ``fold`` and keep the share rule."""
    if cfg.get("fold", -1) >= 0:
        return fold_of(pid, cfg.get("folds", 5)) == cfg["fold"]
    return held_out(pid, cfg["val_players"])


class LevelBatches(IterableDataset):
    """Batches of ``games x moves`` positions: a level, then one of its games, then random own
    moves of that game."""

    def __init__(self, sgfs: PackedStrings, colors: np.ndarray, by_level: list[np.ndarray],
                 cfg: dict, steps: int, seed: int, start: int = 0, stream: int = 1,
                 offset: int = 0, mask_rate: float = 0.0, mask_span: int = 8,
                 player_of: np.ndarray | None = None,
                 groups_by_level: list[list[np.ndarray]] | None = None,
                 span_rate: float = 0.0, span_lo: float = 0.2, span_hi: float = 0.4) -> None:
        self.sgfs, self.colors, self.by_level = sgfs, colors, by_level
        self.cfg, self.steps, self.seed = cfg, steps, seed
        self.start, self.stream = start, stream
        # levelnet_objectives options: a later block of the batch stream, masking, players
        self.offset, self.mask_rate, self.mask_span = offset, mask_rate, mask_span
        self.player_of = player_of
        # player-balanced draws (a level, then a player, then a game); per-game span masking
        self.groups_by_level = groups_by_level
        self.span_rate, self.span_lo, self.span_hi = span_rate, span_lo, span_hi

    def game(self, rng: np.random.Generator, level: int) -> np.ndarray:
        k = self.cfg["moves"]
        while True:
            if self.groups_by_level is None:
                r = self.by_level[level][rng.integers(len(self.by_level[level]))]
            else:  # every player of the level equally likely, then one of his games
                grp = self.groups_by_level[level]
                rows = grp[rng.integers(len(grp))]
                r = rows[rng.integers(len(rows))]
            sgf, color = self.sgfs[r], str(self.colors[r])
            n = own_moves_in(sgf, color, 0, ALL)
            if n == 0:
                continue
            picks = rng.choice(n, k, replace=n < k)
            uniq, inv = np.unique(picks, return_inverse=True)
            w = style_windows(sgf, color, 0, ALL, picks=set(uniq.tolist()))
            if len(w) == len(uniq):  # otherwise an unplayable move cut the game short
                self.last_row = int(r)
                if self.span_rate > 0:  # the plies of the picked moves (span masking)
                    colors, _ = game_points(sgf)
                    own_plies = np.flatnonzero(colors == (0 if color == "B" else 1))
                    self.last_plies, self.last_n = own_plies[picks], len(colors)
                return w[inv]

    def batch(self, rng: np.random.Generator,
              span_rng: np.random.Generator | None = None) -> tuple[torch.Tensor, ...]:
        levels = rng.integers(0, N_LEVELS, self.cfg["games"])
        games, rows, plies, lengths = [], [], [], []
        for lv in levels:
            games.append(self.game(rng, int(lv)))
            rows.append(self.last_row)
            if self.span_rate > 0:
                plies.append(self.last_plies)
                lengths.append(self.last_n)
        x, t = split_windows(np.concatenate(games))
        lv = np.repeat(levels, self.cfg["moves"]).astype(np.int64)
        if self.mask_rate > 0:  # drawn after every position: the same positions as unmasked
            x = mask_history(x, rng, self.mask_rate, self.mask_span)
        if self.span_rate > 0 and span_rng is not None:  # its own generator: same positions
            x = span_mask(x, np.concatenate(plies),
                          np.repeat(np.arange(len(games)), self.cfg["moves"]),
                          np.array(lengths), span_rng, self.span_rate, self.span_lo,
                          self.span_hi)
        out = (torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(t),
               torch.from_numpy(lv))
        if self.player_of is not None:
            pl = np.repeat(self.player_of[np.array(rows)], self.cfg["moves"]).astype(np.int64)
            out = (*out, torch.from_numpy(pl))
        return out

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        if self.stream == 2:  # one generator per batch: restartable (aicup_go.common.resume)
            for j in batch_indices(self.start, self.steps, wid, nw):
                span_rng = (np.random.default_rng(derive_seed(self.seed, "rbnet-span",
                                                              self.offset + j))
                            if self.span_rate > 0 else None)
                yield self.batch(np.random.default_rng(
                    derive_seed(self.seed, "rbnet-batch", self.offset + j)), span_rng)
            return
        rng = np.random.default_rng(derive_seed(self.seed, "rbnet-batches", wid))
        for _ in range(self.steps // nw):
            yield self.batch(rng)


def move_loglik(net: nn.Module, windows: np.ndarray, device: torch.device,
                batch: int = 2048) -> np.ndarray:
    """``(moves, levels)`` log P(move played | position, level) of style windows."""
    x, t = split_windows(windows)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            logp = F.log_softmax(net(torch.from_numpy(np.ascontiguousarray(x[i:i + batch]))
                                     .to(device).float()).float(), dim=2)
            idx = torch.from_numpy(t[i:i + batch]).to(device)[:, None, None].expand(
                -1, logp.shape[1], 1)
            out.append(logp.gather(2, idx)[:, :, 0].double().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, N_LEVELS))


def fit_temperature(game_ll: dict[int, np.ndarray], owner: dict[int, str],
                    level: dict[str, int], seed: int) -> tuple[float, dict]:
    """T minimising the log loss of simulated questions (disjoint groups of k games of one
    held-out player, k in SIZES)."""
    by_player: dict[str, list[int]] = defaultdict(list)
    for g, p in owner.items():
        by_player[p].append(g)
    sums, truth = [], []
    for k in SIZES:
        for p in sorted(by_player):
            gs = by_player[p]
            order = np.random.default_rng(derive_seed(seed, "rbnet-T", k, p)).permutation(len(gs))
            for i in range(len(gs) // k):
                sums.append(sum(game_ll[gs[j]] for j in order[i * k:(i + 1) * k]))
                truth.append(level[p])
    if not sums:  # too few held-out games per player to simulate a question
        return 1.0, {"questions": 0, "nll": None}
    s, y = np.array(sums), np.array(truth)
    best = (np.inf, 1.0)
    for temp in T_GRID:
        z = s / temp
        z = z - z.max(axis=1, keepdims=True)
        nll = float(-(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(axis=1))).mean())
        if nll < best[0]:
            best = (nll, float(temp))
    return best[1], {"questions": len(y), "nll": round(best[0], 4)}


def load_init(model: nn.Module, init: dict) -> None:
    """Load a trained ten-level checkpoint into ``model``."""
    if init.get("heads", N_LEVELS) != N_LEVELS:
        raise SystemExit("--init-from needs a ten-level network")
    model.load_state_dict(init["state_dict"])


def train(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="train the per-level move network for a role")
    ap.add_argument("--role", default="M_A")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="rb-net")
    ap.add_argument("--shuffle-levels", action="store_true", help="negative control")
    ap.add_argument("--config", default="configs/bench/v1.toml")
    ap.add_argument("--data", default="data/raw/v1.0/training")
    ap.add_argument("--runs", default="runs")
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--allow-dirty", action="store_true")
    # training options (levelnet_objectives): all off by default; off is the plain training
    ap.add_argument("--init-from", default="", help="start from this final_model.pth")
    ap.add_argument("--batch-offset", type=int, default=0,
                    help="use batches offset+j of the stream (fresh batches when continuing)")
    ap.add_argument("--excl-lambda", type=float, default=0.0,
                    help="weight of the exclusion loss (exclusion_loss)")
    ap.add_argument("--excl-gap", type=int, default=2)
    ap.add_argument("--mix-l2", type=float, default=0.0,
                    help="per-player bias: the neighbour mixture (NeighbourMix) on, with this pull")
    ap.add_argument("--mask-rate", type=float, default=0.0,
                    help="share of positions with the order of the last moves hidden "
                         "(mask_history)")
    ap.add_argument("--mask-span", type=int, default=8)
    ap.add_argument("--label-noise", type=float, default=0.0,
                    help="positive control: this share of the training players "
                    "gets a level one off")
    # more training options: sampling, heads, losses
    ap.add_argument("--balance-players", action="store_true",
                    help="player-balanced draws: a level, then a player, then a game")
    ap.add_argument("--span-rate", type=float, default=0.0,
                    help="share of games with one hidden-order span (span_mask)")
    ap.add_argument("--span-lo", type=float, default=0.2)
    ap.add_argument("--span-hi", type=float, default=0.4)
    ap.add_argument("--ordinal-heads", type=float, default=0.0,
                    help="level heads on one strength axis (OrdinalHeads), this pull on the "
                         "residuals")
    ap.add_argument("--disc-weight", type=float, default=0.0,
                    help="weight of the per-game level cross-entropy (discriminative_loss)")
    ap.add_argument("--disc-smooth", type=float, default=0.1)
    ap.add_argument("--disc-adjacent", action="store_true",
                    help="only the label and its neighbours compete")
    ap.add_argument("--freeze-trunk", action="store_true",
                    help="train the level heads only (with --init-from)")
    ap.add_argument("--reset-heads", action="store_true",
                    help="a probe: fresh level heads on a loaded ten-level network")
    ap.add_argument("--random-trunk", action="store_true",
                    help="a probe: --freeze-trunk on an untrained trunk (the floor)")
    add_arguments(ap)
    args = ap.parse_args(argv)
    validate_arguments(args)
    extended = (args.excl_lambda > 0 or args.mix_l2 > 0 or args.mask_rate > 0
                or args.batch_offset > 0 or args.label_noise > 0 or args.balance_players
                or args.span_rate > 0 or args.ordinal_heads > 0 or args.disc_weight > 0
                or args.freeze_trunk)
    if extended and args.stream != 2:
        raise SystemExit("the extra training options need --stream 2")
    if args.ordinal_heads > 0 and args.init_from:
        raise SystemExit("--ordinal-heads starts from scratch")
    if args.freeze_trunk and not args.init_from and not args.random_trunk:
        raise SystemExit("--freeze-trunk needs --init-from (or --random-trunk for the floor)")
    if args.random_trunk and (args.init_from or not args.freeze_trunk):
        raise SystemExit("--random-trunk goes with --freeze-trunk and no --init-from")
    if args.reset_heads and not args.init_from:
        raise SystemExit("--reset-heads needs --init-from")
    require_hash_seed()
    state = check_clean(args.allow_dirty)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {k: getattr(args, k) for k in DEFAULTS}
    if args.resume:
        check_resume(Path(args.resume), vars(args), state, env_snapshot())

    _, corpus, mask = load_role(args.config, args.data, args.role)
    mask_sha = mask_fingerprint(mask)
    rows_by_player: dict[str, list[int]] = defaultdict(list)
    for r in np.flatnonzero(mask):
        rows_by_player[corpus.player_id[r]].append(int(r))
    players = sorted(rows_by_player)
    level = {p: LEVEL_INDEX[corpus.level[rows_by_player[p][0]]] for p in players}
    val = [p for p in players if is_held_out(p, cfg)]
    train_players = [p for p in players if not is_held_out(p, cfg)]
    train_level = dict(level)
    if args.shuffle_levels:  # negative control: every training player gets another's level
        perm = np.random.default_rng(derive_seed(args.seed, "rbnet-shuffle")).permutation(
            len(train_players))
        train_level = {p: level[train_players[j]] for p, j in zip(train_players, perm)}
    noisy = noisy_levels(train_players, train_level, args.label_noise, args.seed)
    train_level.update(noisy)
    by_level = [np.array([r for p in train_players if train_level[p] == lv
                          for r in rows_by_player[p]]) for lv in range(N_LEVELS)]
    val_rows = {p: sorted(rows_by_player[p])[:args.val_games] for p in val}
    sgfs = PackedStrings(corpus.sgf)
    colors = np.array(corpus.color)
    del corpus
    if args.resume:
        run = Path(args.resume)
    else:
        run = new_run_dir(args.runs, "rank", f"{args.name}-{args.role}-s{args.seed}")
        write_run_meta(run, vars(args), state)
    print(f"{len(train_players)} training players, {len(val)} held out", flush=True)

    groups_by_level = ([[np.array(rows_by_player[p]) for p in train_players
                         if train_level[p] == lv] for lv in range(N_LEVELS)]
                       if args.balance_players else None)
    val_by_level = [np.array([r for p in val if level[p] == lv for r in val_rows[p]])
                    for lv in range(N_LEVELS)]
    val_ds = LevelBatches(sgfs, colors, val_by_level, cfg, 0, args.seed)
    val_rng = np.random.default_rng(derive_seed(0, "rbnet-val-batches"))
    val_batches = [val_ds.batch(val_rng) for _ in range(8)]
    model = LevelNet(args.channels, args.blocks).to(device)
    if args.ordinal_heads > 0:  # the heads on one strength axis (saved as free heads)
        model.ordinal = OrdinalHeads(args.channels, N_LEVELS).to(device)
    if args.init_from:  # continue a trained network
        init = torch.load(args.init_from, map_location=device)
        if (init["config"]["channels"], init["config"]["blocks"]) != (args.channels, args.blocks):
            raise SystemExit(f"{args.init_from} has another size than --channels/--blocks")
        load_init(model, init)
        if args.reset_heads:  # the loaded trunk with fresh heads
            model.point.reset_parameters()
            model.passes.reset_parameters()
            print(f"trunk from {args.init_from}; the level heads reset", flush=True)
    if args.freeze_trunk:  # only the level heads learn; the trunk's batch norms stay put
        for part in (model.conv_in, model.bn_in, model.layers):
            for prm in part.parameters():
                prm.requires_grad_(False)
    mix = None
    groups = [{"params": list(model.parameters())}]
    disc_scale = None
    if args.disc_weight > 0:  # a learnt scale on the summed log-likelihoods (log, from 0)
        disc_scale = nn.Parameter(torch.zeros((), device=device))
        groups.append({"params": [disc_scale], "weight_decay": 0.0})
    if args.mix_l2 > 0:
        pindex = {p: i for i, p in enumerate(train_players)}
        player_of = np.full(len(colors), -1, dtype=np.int64)
        for p in train_players:
            player_of[rows_by_player[p]] = pindex[p]
        mix = NeighbourMix(len(train_players)).to(device)
        groups.append({"params": list(mix.parameters()), "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_factor(s, args.steps, args.warmup))
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema), use_buffers=True)
    ck = Checkpoint(run, args.checkpoint_every, args.max_minutes, args.yield_file,
                    {"train_mask_sha256": mask_sha, "players": fingerprint(train_players)})
    start, history, elapsed, window = 0, [], 0.0, (0.0, 0.0, 0)
    if args.resume:
        saved = ck.load()
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["opt"])
        sched.load_state_dict(saved["sched"])
        if mix is not None:
            mix.load_state_dict(saved["mix"])
        if disc_scale is not None:
            with torch.no_grad():
                disc_scale.copy_(saved["disc_scale"])
        start, history, elapsed, window = (saved["step"], saved["history"], saved["minutes"],
                                           saved["window"])
        print(f"resumed {run} at step {start}", flush=True)
    loader = DataLoader(LevelBatches(sgfs, colors, by_level, cfg, args.steps, args.seed, start,
                                     args.stream, args.batch_offset, args.mask_rate,
                                     args.mask_span, player_of if mix is not None else None,
                                     groups_by_level, args.span_rate, args.span_lo,
                                     args.span_hi),
                        batch_size=None, num_workers=args.workers, pin_memory=True,
                        generator=loader_generator(args.seed, args.stream))

    def loss_acc(net: nn.Module, x, t, lv) -> tuple[torch.Tensor, torch.Tensor]:
        x, t, lv = (a.to(device, non_blocking=True) for a in (x, t, lv))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = net(x.float())
        own = logits.float()[torch.arange(len(lv), device=device), lv]
        return F.cross_entropy(own, t), (own.argmax(1) == t).float().mean()

    def freeze_norms() -> None:
        if args.freeze_trunk:
            model.bn_in.eval()
            model.layers.eval()

    def objective(net: nn.Module, x, t, lv, pl) -> tuple[torch.Tensor, torch.Tensor]:
        """The training loss with the optional terms (exclusion, neighbour mixture, per-game
        level cross-entropy)."""
        x, t, lv = (a.to(device, non_blocking=True) for a in (x, t, lv))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = net(x.float())
        lp = level_loglik(logits, t)
        own = logits.float()[torch.arange(len(lv), device=device), lv]
        if mix is not None:
            pl = pl.to(device, non_blocking=True)
            loss = mix.nll(lp, lv, pl) + args.mix_l2 * mix.penalty(pl)
        else:
            loss = -lp[torch.arange(len(lv), device=device), lv].mean()
        if args.excl_lambda > 0:
            loss = loss + args.excl_lambda * exclusion_loss(lp, lv, args.excl_gap)
        if disc_scale is not None:
            loss = loss + args.disc_weight * discriminative_loss(
                lp, lv, args.moves, disc_scale.exp(), args.disc_smooth, args.disc_adjacent)
        return loss, (own.argmax(1) == t).float().mean()

    def validate() -> dict[str, float]:
        row = {}
        for tag, net in (("val", ema), ("val_raw", model)):
            net.eval()
            with torch.no_grad():
                out = [loss_acc(net, *b) for b in val_batches]
            net.train()
            if net is model:
                freeze_norms()
            row[f"{tag}_loss"] = float(np.mean([o[0].item() for o in out]))
            row[f"{tag}_acc"] = float(np.mean([o[1].item() for o in out]))
        return row

    t0 = time.time()
    loss_sum, acc_sum, n = window
    model.train()
    freeze_norms()
    for step, batch in enumerate(loader, start + 1):
        x, t, lv = batch[:3]
        if args.excl_lambda > 0 or mix is not None or disc_scale is not None:
            loss, acc = objective(model, x, t, lv, batch[3] if len(batch) > 3 else None)
        else:
            loss, acc = loss_acc(model, x, t, lv)
        if args.ordinal_heads > 0:
            loss = loss + args.ordinal_heads * model.ordinal.penalty()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        ema.update_parameters(model)
        loss_sum, acc_sum, n = loss_sum + loss.item(), acc_sum + acc.item(), n + 1
        if step % args.log_every == 0 or step == args.steps:
            row = {"step": step, "loss": loss_sum / n, "acc": acc_sum / n,
                   "minutes": elapsed + (time.time() - t0) / 60, **validate()}
            history.append(row)
            print("  " + " ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                                  for k, v in row.items()), flush=True)
            loss_sum, acc_sum, n = 0.0, 0.0, 0
        if ck.due(step, args.steps):
            extra = {"mix": mix.state_dict()} if mix is not None else {}
            if disc_scale is not None:
                extra["disc_scale"] = disc_scale.detach().clone()
            ck.save(step=step, model=model.state_dict(), ema=ema.state_dict(),
                    opt=opt.state_dict(), sched=sched.state_dict(), history=history,
                    window=(loss_sum, acc_sum, n), minutes=elapsed + (time.time() - t0) / 60,
                    **extra)
            reason = ck.stop_requested()
            if reason:
                ck.log_segment(start, step, reason, state["commit"])
                print(f"paused at step {step} ({reason}); continue with --resume {run}",
                      flush=True)
                return PAUSED
    if args.checkpoint_every:
        ck.log_segment(start, args.steps, "finished", state["commit"])

    # held-out players: per-game log-likelihood sums, the diagonal check, the temperature
    net = ema.module.eval()
    if args.ordinal_heads > 0:  # back to free heads: the saved network is an ordinary LevelNet
        net.ordinal.plain(net.point, net.passes)
        del net.ordinal
    game_ll, owner = {}, {}
    per_move = np.zeros((N_LEVELS, N_LEVELS))
    moves = np.zeros(N_LEVELS)
    for p in val:
        for r in val_rows[p]:
            w = style_windows(sgfs[r], str(colors[r]), 0, ALL)
            if len(w) == 0:
                continue
            ll = move_loglik(net, w, device)
            game_ll[r], owner[r] = ll.sum(axis=0), p
            per_move[level[p]] += ll.sum(axis=0)
            moves[level[p]] += len(ll)
    diag = per_move / np.maximum(moves, 1)[:, None]
    diag_hits = int(sum(np.argmax(diag[i]) == i for i in range(N_LEVELS) if moves[i]))
    temperature, t_info = fit_temperature(game_ll, owner, level, args.seed)
    ckpt = run / "final_model.pth"
    torch.save({"config": cfg, "state_dict": net.state_dict(), "temperature": temperature}, ckpt)
    with open(run / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(history)
    write_json(run / "summary.json", {
        "run_id": run.name, "task": "rank", "method": args.name, "role": args.role,
        "train_mask_sha256": mask_sha, "seed": args.seed, "config": cfg,
        "shuffle_levels": args.shuffle_levels, "players": len(train_players),
        "held_out_players": len(val), "final": history[-1], "temperature": temperature,
        "temperature_fit": t_info, "diagonal_hits": diag_hits,
        "diagonal_mean_loglik": np.round(diag, 4).tolist(),
        "minutes": elapsed + (time.time() - t0) / 60, "stream": args.stream,
        "objectives": {"init_from": args.init_from,
                       "init_sha256": sha256_file(Path(args.init_from)) if args.init_from else "",
                       "batch_offset": args.batch_offset,
                       "excl_lambda": args.excl_lambda, "excl_gap": args.excl_gap,
                       "mix_l2": args.mix_l2, "mask_rate": args.mask_rate,
                       "mask_span": args.mask_span, "label_noise": args.label_noise,
                       "noisy_players": len(noisy), "balance_players": args.balance_players,
                       "span_rate": args.span_rate, "span_lo": args.span_lo,
                       "span_hi": args.span_hi, "ordinal_heads": args.ordinal_heads,
                       "disc_weight": args.disc_weight, "disc_smooth": args.disc_smooth,
                       "disc_adjacent": args.disc_adjacent, "freeze_trunk": args.freeze_trunk,
                       "reset_heads": args.reset_heads, "random_trunk": args.random_trunk},
        "checkpoints": {ckpt.name: sha256_file(ckpt)}})
    print(f"diagonal {diag_hits}/10, temperature {temperature:.3g}; run dir {run}")
    return 0


class LevelNetRank:
    """Bench predictor. Per-game log-likelihood sums are cached."""

    task = "rank"

    def __init__(self, checkpoint: str, batch: int = 2048, processes: int = 8) -> None:
        self.checkpoint, self.batch, self.processes = checkpoint, batch, processes
        ck = torch.load(checkpoint, map_location="cpu")
        self.cfg, self.temperature = ck["config"], ck["temperature"]
        self.name = "rb-net"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = LevelNet(self.cfg["channels"], self.cfg["blocks"])
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval().to(self.device)
        self.cache: dict[tuple[str, str], np.ndarray] = {}

    def params(self) -> dict[str, object]:
        return {"checkpoint": self.checkpoint, "checkpoint_sha256": sha256_file(self.checkpoint),
                "temperature": self.temperature}

    def _embed(self, jobs: list[tuple[str, str]]) -> None:
        todo = sorted({j for j in jobs if j not in self.cache})
        args = [(s, c, 0, ALL) for s, c in todo]
        if self.processes <= 1:
            for job, a in zip(todo, args):
                self.cache[job] = move_loglik(self.model, style_windows_job(a), self.device,
                                              self.batch).sum(axis=0)
            return
        ctx = multiprocessing.get_context("forkserver")
        with ctx.Pool(self.processes) as pool:
            for job, w in zip(todo, pool.imap(style_windows_job, args, chunksize=16)):
                self.cache[job] = move_loglik(self.model, w, self.device, self.batch).sum(axis=0)

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], np.ndarray]]:
        out = {}
        for pool, qs in inp.questions.items():
            self._embed([(s, c) for q in qs for s, c in zip(q.sgfs, q.colors)])
            z = np.stack([sum(self.cache[(s, c)] for s, c in zip(q.sgfs, q.colors))
                          for q in qs]) / self.temperature
            z = z - z.max(axis=1, keepdims=True)
            p = np.exp(z)
            out[pool] = ([q.question_id for q in qs], p / p.sum(axis=1, keepdims=True))
        return out


if __name__ == "__main__":
    raise SystemExit(train())
