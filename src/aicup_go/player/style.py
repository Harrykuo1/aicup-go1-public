"""A learned per-game style vector, averaged over games (`player`).

A small ResNet turns each own-move window (``common.windows``) into a move vector; a game is the
normalised mean, trained with the GE2E loss and saved as EMA weights. ``StylePlayer`` ranks
candidates by the cosine of mean game vectors. Options: ``--mask-rate``, ``--hard-share``.

    PYTHONHASHSEED=0 uv run --locked python -m aicup_go.player.style --role M_A --seed 0
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import multiprocessing
import time
from collections import defaultdict
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.bench.roles import PackedStrings, load_role, mask_fingerprint
from aicup_go.common.features import opening_counts, opening_matrix
from aicup_go.common.moves import game_points
from aicup_go.common.repro import derive_seed, require_hash_seed, seed_everything
from aicup_go.common.runs import check_clean, new_run_dir, sha256_file, write_json, write_run_meta
from aicup_go.common.windows import PLANES, own_moves_in, style_windows, style_windows_job
from aicup_go.models.official import ResidualBlock
from aicup_go.rank.levelnet_objectives import mask_history, span_mask

DEFAULTS = {"lo": 0, "span": 60, "players": 64, "games": 4, "moves": 8, "steps": 20_000,
            "lr": 1e-3, "weight_decay": 1e-4, "warmup": 500, "ema": 0.999, "channels": 64,
            "blocks": 6, "dim": 128, "workers": 8, "val_players": 0.05}
ARCH = ("lo", "span", "channels", "blocks", "dim")
HARD_K, HARD_TOP = 8, 10


class StyleNet(nn.Module):
    """``(N, PLANES, 19, 19)`` windows -> ``(N, dim)`` move vectors."""

    def __init__(self, channels: int = 64, blocks: int = 6, dim: int = 128) -> None:
        super().__init__()
        self.conv_in = nn.Conv2d(PLANES, channels, 3, padding=1)
        self.bn_in = nn.BatchNorm2d(channels)
        self.layers = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])
        self.head = nn.Linear(channels, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layers(F.relu(self.bn_in(self.conv_in(x))))
        return self.head(h.mean(dim=(2, 3)))


WL_FEATS = ("at", "mean", "dev")


class WLStyleNet(nn.Module):
    """The style network on the trunk of the `rank` level network (``rank.levelnet.LevelNet``,
    same layer names, so its weights load as they are). ``(N, PLANES, 19, 19)`` windows ->
    ``(N, dim)`` move vectors. The trunk reads the window without its move plane (the level
    network's input: the position before the move); the move plane (one-hot, zeros for a pass)
    picks what goes to the head:

    - ``at``: the trunk's map at the point played;
    - ``mean``: the map's board mean;
    - ``dev``: ``at`` minus the map expected under the level heads' mean policy over the 361
      points (what was chosen against what a player of any level would have chosen there).

    The level heads (``point``) only give that policy and are never trained."""

    def __init__(self, channels: int = 192, blocks: int = 8, dim: int = 128,
                 feats: Sequence[str] = WL_FEATS, hidden: int = 256, levels: int = 10) -> None:
        super().__init__()
        bad = [f for f in feats if f not in WL_FEATS]
        if bad or not feats:
            raise ValueError(f"feats: some of {WL_FEATS}, got {list(feats)}")
        self.feats = tuple(feats)
        self.conv_in = nn.Conv2d(PLANES - 1, channels, 3, padding=1)
        self.bn_in = nn.BatchNorm2d(channels)
        self.layers = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])
        self.point = nn.Conv2d(channels, levels, 1)
        self.point.requires_grad_(False)
        self.head = nn.Sequential(nn.Linear(channels * len(self.feats), hidden), nn.ReLU(),
                                  nn.Linear(hidden, dim))

    def trunk_parameters(self) -> list[nn.Parameter]:
        return [*self.conv_in.parameters(), *self.bn_in.parameters(), *self.layers.parameters()]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layers(F.relu(self.bn_in(self.conv_in(x[:, :PLANES - 1]))))
        mv = x[:, PLANES - 1].to(h.dtype)
        at = (h * mv[:, None]).sum(dim=(2, 3))  # not einsum: its backward asks Triton to build
        parts = []
        if "at" in self.feats:
            parts.append(at)
        if "mean" in self.feats:
            parts.append(h.mean(dim=(2, 3)))
        if "dev" in self.feats:
            pi = torch.softmax(self.point(h).flatten(2).float(), dim=-1).mean(1)
            parts.append(at - (h * pi.reshape(-1, 1, 19, 19).to(h.dtype)).sum(dim=(2, 3)))
        return self.head(torch.cat(parts, dim=1))


def load_wl_trunk(model: WLStyleNet, checkpoint: str) -> list[str]:
    """The level network's trunk and level heads into ``model``; returns the names loaded."""
    sd = torch.load(checkpoint, map_location="cpu")["state_dict"]
    keep = {k: v for k, v in sd.items() if k.startswith(("conv_in.", "bn_in.", "layers.", "point."))}
    missing, unexpected = model.load_state_dict(keep, strict=False)
    if unexpected or any(not k.startswith("head.") for k in missing):
        raise ValueError(f"WL trunk does not fit: missing {missing}, unexpected {unexpected}")
    return sorted(keep)


def build_net(cfg: dict) -> nn.Module:
    """The network a checkpoint's ``config`` names (``StyleNet`` unless ``arch`` is wl)."""
    if cfg.get("arch", "pa") == "wl":
        return WLStyleNet(cfg["channels"], cfg["blocks"], cfg["dim"], cfg["feats"].split(","),
                          cfg["hidden"])
    return StyleNet(cfg["channels"], cfg["blocks"], cfg["dim"])


def ge2e_loss(e: torch.Tensor, scale: torch.Tensor, same: torch.Tensor | None = None
              ) -> tuple[torch.Tensor, torch.Tensor]:
    """GE2E softmax loss and accuracy for ``e`` of shape ``(P, G, D)`` (normalised game vectors
    of P players): each game against every player's centroid, where its own player's centroid
    leaves the game out. ``same`` ``(P, G, G)`` bool, optional: which rows of a player are the
    same game (the diagonal included); the own centroid then leaves out every row of that game,
    not only the row itself, so repeated copies of a game never count toward its own centroid.
    Without ``same`` the arithmetic is the plain one."""
    p, g, _ = e.shape
    total = e.sum(1)
    cent = F.normalize(total / g, dim=-1)
    if same is None:
        own = F.normalize((total[:, None, :] - e) / (g - 1), dim=-1)
    else:
        drop = torch.einsum("pgh,phd->pgd", same.to(e.dtype), e)
        left = (g - same.sum(-1)).clamp(min=1).to(e.dtype)[..., None]
        own = F.normalize((total[:, None, :] - drop) / left, dim=-1)
    sim = torch.einsum("pgd,kd->pgk", e, cent)
    mask = torch.eye(p, dtype=torch.bool, device=e.device)[:, None, :].expand(p, g, p)
    sim = torch.where(mask, (e * own).sum(-1, keepdim=True).expand(p, g, p), sim)
    logits = (scale * sim).reshape(p * g, p).float()
    target = torch.arange(p, device=e.device).repeat_interleave(g)
    loss = F.cross_entropy(logits, target)
    return loss, (logits.argmax(1) == target).float().mean()


EXAM_QUERY_SIZES = (1, 2, 3, 5)


def exam_loss(e: torch.Tensor, scale: torch.Tensor, refs: int,
              sizes: tuple[int, ...] = EXAM_QUERY_SIZES) -> tuple[torch.Tensor, torch.Tensor]:
    """The added test set's shape as a loss: of each player's ``G`` games the first
    ``refs`` are the reference set and the next ``max(sizes)`` the query games; for every size q
    the mean of the first q query games (normalised, as the predictor's set vector) is told
    against every player's normalised reference mean. Cross entropy over the P players, all
    sizes pooled; accuracy alongside. ``e`` is ``(P, G, D)`` with ``G >= refs + max(sizes)``."""
    p, g, _ = e.shape
    if g < refs + max(sizes):
        raise ValueError(f"exam_loss needs {refs + max(sizes)} games a player, got {g}")
    ref = F.normalize(e[:, :refs].mean(1), dim=-1)
    logits = torch.cat([scale * (F.normalize(e[:, refs:refs + q].mean(1), dim=-1) @ ref.T)
                        for q in sizes]).float()
    target = torch.arange(p, device=e.device).repeat(len(sizes))
    return F.cross_entropy(logits, target), (logits.argmax(1) == target).float().mean()


def mixup_loss(e: torch.Tensor, scale: torch.Tensor, lam: torch.Tensor, perm: torch.Tensor,
               loo: bool = False) -> torch.Tensor:
    """Mixup between players: player i's game g mixed with game g of
    player ``perm[i]`` (``lam[i]`` of i), told against every player's centroid with the soft
    target ``lam[i]`` on i and ``1 - lam[i]`` on ``perm[i]``. ``e`` ``(P, G, D)`` normalised.

    ``loo``: the centroids a mixed game g is told against leave game g out of every
    player (both games it was mixed from are then outside their players' centroids, as a test
    question is outside its player's reference games); off, the centroid is every game's mean."""
    p = e.shape[0]
    m = F.normalize(lam[:, None, None] * e + (1 - lam[:, None, None]) * e[perm], dim=-1)
    if loo:
        g = e.shape[1]
        cent_g = F.normalize((e.sum(1)[None] - e.transpose(0, 1)) / (g - 1), dim=-1)  # (G, P, D)
        logp = F.log_softmax((scale * torch.einsum("pgd,gkd->pgk", m, cent_g)).float(), dim=-1)
    else:
        cent = F.normalize(e.mean(1), dim=-1)
        logp = F.log_softmax((scale * torch.einsum("pgd,kd->pgk", m, cent)).float(), dim=-1)
    target = torch.zeros(p, p, device=e.device)
    idx = torch.arange(p, device=e.device)
    target[idx, idx] += lam
    target[idx, perm] += 1 - lam
    return -(logp * target[:, None, :]).sum(-1).mean()


def game_windows(sgf: str, color: str, lo: int, hi: int, k: int,
                 rng: np.random.Generator) -> np.ndarray:
    """``k`` windows of random own moves in ``[lo, hi)`` (with replacement when fewer)."""
    return game_windows_plies(sgf, color, lo, hi, k, rng)[0]


def game_windows_plies(sgf: str, color: str, lo: int, hi: int, k: int,
                       rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, int]:
    """``game_windows`` with each window's ply and the plies in range (for span masking)."""
    n = own_moves_in(sgf, color, lo, hi)
    picks = rng.choice(n, k, replace=n < k)
    uniq, inv = np.unique(picks, return_inverse=True)
    w = style_windows(sgf, color, lo, hi, picks=set(uniq.tolist()))[inv]
    colors, _ = game_points(sgf)
    own = np.flatnonzero(colors[:hi] == (0 if color == "B" else 1))
    own = own[own >= lo]
    return w, own[picks] - lo, min(hi, len(colors)) - lo


class StyleBatches(IterableDataset):
    """Whole batches ``(players, games, moves, PLANES, 19, 19)`` uint8 of distinct players."""

    def __init__(self, sgfs: PackedStrings, colors: np.ndarray, groups: list[np.ndarray],
                 cfg: dict, steps: int, seed: int, mask_rate: float = 0.0, mask_span: int = 8,
                 neighbours: np.ndarray | None = None, hard_share: float = 0.0,
                 hard_group: int = 4, span_rate: float = 0.0, span_lo: float = 0.2,
                 span_hi: float = 0.4) -> None:
        self.sgfs, self.colors, self.groups = sgfs, colors, groups
        self.cfg, self.steps, self.seed = cfg, steps, seed
        self.mask_rate, self.mask_span = mask_rate, mask_span
        self.neighbours, self.hard_share, self.hard_group = neighbours, hard_share, hard_group
        self.span_rate, self.span_lo, self.span_hi = span_rate, span_lo, span_hi

    def players(self, rng: np.random.Generator) -> list[int]:
        """The batch's distinct players: at random, or with look-alike groups first."""
        n = self.cfg["players"]
        if self.neighbours is None or self.hard_share <= 0:
            return [int(j) for j in rng.choice(len(self.groups), n, replace=False)]
        want = round(n * self.hard_share / self.hard_group) * self.hard_group
        chosen: list[int] = []
        taken: set[int] = set()
        for a in rng.permutation(len(self.groups)):
            if len(chosen) >= want:
                break
            near = [int(j) for j in self.neighbours[a] if j != a and j not in taken]
            if a in taken or len(near) < self.hard_group - 1:
                continue
            for j in (int(a), *rng.choice(near, self.hard_group - 1, replace=False).tolist()):
                chosen.append(j)
                taken.add(j)
        rest = [int(j) for j in rng.permutation(len(self.groups)) if j not in taken]
        return chosen + rest[:n - len(chosen)]

    def batch(self, rng: np.random.Generator, mask_rng: np.random.Generator | None = None,
              span_rng: np.random.Generator | None = None) -> torch.Tensor:
        c = self.cfg
        lo, hi = c["lo"], c["lo"] + c["span"]
        x = np.empty((c["players"], c["games"], c["moves"], PLANES, 19, 19), dtype=np.uint8)
        plies = np.zeros((c["players"], c["games"], c["moves"]), dtype=np.int64)
        lengths = np.zeros((c["players"], c["games"]), dtype=np.int64)
        for i, j in enumerate(self.players(rng)):
            for g, r in enumerate(rng.choice(self.groups[j], c["games"], replace=False)):
                x[i, g], plies[i, g], lengths[i, g] = game_windows_plies(
                    self.sgfs[r], str(self.colors[r]), lo, hi, c["moves"], rng)
        if self.mask_rate > 0 and mask_rng is not None:
            x = mask_history(x.reshape(-1, PLANES, 19, 19), mask_rng, self.mask_rate,
                             self.mask_span).reshape(x.shape)
        if self.span_rate > 0 and span_rng is not None:  # span masking
            ng = c["players"] * c["games"]
            x = span_mask(x.reshape(-1, PLANES, 19, 19), plies.reshape(-1),
                          np.repeat(np.arange(ng), c["moves"]), lengths.reshape(-1), span_rng,
                          self.span_rate, self.span_lo, self.span_hi).reshape(x.shape)
        return torch.from_numpy(x)

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        rng = np.random.default_rng(derive_seed(self.seed, "pa-batches", wid))
        mask_rng = np.random.default_rng(derive_seed(self.seed, "pa-mask", wid))
        span_rng = np.random.default_rng(derive_seed(self.seed, "pa-span", wid))
        for _ in range(self.steps // nw):
            yield self.batch(rng, mask_rng, span_rng)


def opening_neighbours(sgfs: PackedStrings, colors: np.ndarray, groups: list[np.ndarray],
                       top: int = HARD_TOP, k: int = HARD_K
                       ) -> tuple[np.ndarray, np.ndarray, float]:
    """``(len(groups), top)`` indices of each player's nearest players by the cosine of their
    B0 tables (most similar first, the player itself left out), those cosines, and the mean
    cosine over all pairs (the reference)."""
    tables = np.stack([opening_counts(opening_matrix(
        [sgfs[r] for r in g], [str(colors[r]) for r in g], k), k) for g in groups])
    tables /= np.maximum(np.linalg.norm(tables, axis=1, keepdims=True), 1e-12)
    tables = tables.astype(np.float32)
    out = np.empty((len(groups), top), dtype=np.int64)
    cos = np.empty((len(groups), top), dtype=np.float32)
    total = 0.0
    for i in range(0, len(groups), 1024):
        sim = tables[i:i + 1024] @ tables.T
        sim[np.arange(len(sim)), np.arange(i, i + len(sim))] = -np.inf
        total += float(sim[np.isfinite(sim)].sum(dtype=np.float64))
        part = np.argpartition(-sim, top, axis=1)[:, :top]
        order = np.argsort(-np.take_along_axis(sim, part, axis=1), axis=1, kind="stable")
        out[i:i + len(sim)] = np.take_along_axis(part, order, axis=1)
        cos[i:i + len(sim)] = np.take_along_axis(sim, out[i:i + len(sim)], axis=1)
    return out, cos, total / max(len(groups) * (len(groups) - 1), 1)


def lr_factor(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def held_out(pid: str, share: float) -> bool:
    h = hashlib.blake2b(f"pa-val|{pid}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") % 1000 < share * 1000


def player_groups(corpus, mask: np.ndarray, cfg: dict, shuffle: bool, seed: int
                  ) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Training and held-out groups of rows (one per player with at least ``games`` games that
    have own moves in the range). ``shuffle`` deals the rows out again at random, keeping the
    group sizes: the negative control."""
    lo, hi = cfg["lo"], cfg["lo"] + cfg["span"]
    by_player: dict[str, list[int]] = defaultdict(list)
    for r in np.flatnonzero(mask):
        if own_moves_in(corpus.sgf[r], corpus.color[r], lo, hi) > 0:
            by_player[corpus.player_id[r]].append(int(r))
    train, val = [], []
    for pid in sorted(by_player):
        if len(by_player[pid]) >= cfg["games"]:
            (val if held_out(pid, cfg["val_players"]) else train).append(
                np.array(by_player[pid]))
    if shuffle:
        rng = np.random.default_rng(derive_seed(seed, "pa-shuffle"))
        rows = rng.permutation(np.concatenate(train))
        cuts = np.cumsum([len(g) for g in train])[:-1]
        train = np.split(rows, cuts)
    return train, val


def train(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="train the style network for a model role")
    ap.add_argument("--role", default="M_A")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="pa")
    ap.add_argument("--shuffle-players", action="store_true", help="negative control")
    ap.add_argument("--config", default="configs/bench/v1.toml")
    ap.add_argument("--data", default="data/raw/v1.0/training")
    ap.add_argument("--runs", default="runs")
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    ap.add_argument("--log-every", type=int, default=1000)
    # --mask-rate: for that share of the move windows, the order of the last 2..mask_span moves
    # is hidden (rank.levelnet_objectives.mask_history, its own random stream). --hard-share:
    # that share of a batch's players comes in groups of hard_group opening look-alikes (the
    # cosine of their B0 tables), so the GE2E loss must tell apart players whose openings match.
    ap.add_argument("--mask-rate", type=float, default=0.0,
                    help="share of move windows with the order of the last moves hidden")
    ap.add_argument("--mask-span", type=int, default=8)
    ap.add_argument("--hard-share", type=float, default=0.0,
                    help="share of a batch drawn as opening look-alikes")
    ap.add_argument("--hard-group", type=int, default=4)
    ap.add_argument("--span-rate", type=float, default=0.0,
                    help="share of games with one hidden-order span (span masking)")
    ap.add_argument("--span-lo", type=float, default=0.2)
    ap.add_argument("--span-hi", type=float, default=0.4)
    ap.add_argument("--arch", choices=("pa", "wl"), default="pa",
                    help="wl: the level network's trunk; pa: the style network's own net "
                         "(StyleNet)")
    ap.add_argument("--init", default="", help="wl: a level network checkpoint (empty: random)")
    ap.add_argument("--feats", default=",".join(WL_FEATS), help="wl: what the head reads")
    ap.add_argument("--hidden", type=int, default=256, help="wl: the head's hidden width")
    ap.add_argument("--trunk-lr", type=float, default=-1.0, help="wl: the trunk's lr (-1: --lr)")
    ap.add_argument("--freeze-steps", type=int, default=0,
                    help="wl: the trunk stays fixed for these first steps")
    ap.add_argument("--save-fracs", default="",
                    help="also save the EMA weights at these shares of the steps, e.g. 0.25,0.5")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args(argv)
    if args.hard_share > 0 and args.shuffle_players:
        ap.error("--hard-share is not meant for the shuffled control")
    if args.arch == "pa" and (args.init or args.trunk_lr > 0 or args.freeze_steps):
        ap.error("--init, --trunk-lr and --freeze-steps belong to --arch wl")
    save_at = {round(float(f) * args.steps): f for f in args.save_fracs.split(",") if f}
    require_hash_seed()
    state = check_clean(args.allow_dirty)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {k: getattr(args, k) for k in DEFAULTS}

    _, corpus, mask = load_role(args.config, args.data, args.role)
    mask_sha = mask_fingerprint(mask)
    groups, val_groups = player_groups(corpus, mask, cfg, args.shuffle_players, args.seed)
    sgfs = PackedStrings(corpus.sgf)
    colors = np.array(corpus.color)
    del corpus
    neighbours, look_alike = None, {}
    if args.hard_share > 0:
        neighbours, cos, cos_all = opening_neighbours(sgfs, colors, groups)
        look_alike = {"cos_nearest_mean": float(cos[:, 0].mean()),
                      "cos_top_mean": float(cos.mean()), "cos_all_pairs_mean": cos_all}
        print(f"opening look-alikes: {look_alike}", flush=True)
    run = new_run_dir(args.runs, "player", f"{args.name}-{args.role}-s{args.seed}")
    write_run_meta(run, vars(args), state)
    print(f"{len(groups)} training players, {len(val_groups)} held out", flush=True)

    val_ds = StyleBatches(sgfs, colors, val_groups, cfg, 0, args.seed)
    val_rng = np.random.default_rng(derive_seed(0, "pa-val-batches"))
    val_batches = [val_ds.batch(val_rng) for _ in range(8)]
    ds = StyleBatches(sgfs, colors, groups, cfg, args.steps, args.seed, args.mask_rate,
                      args.mask_span, neighbours, args.hard_share, args.hard_group,
                      args.span_rate, args.span_lo, args.span_hi)
    loader = DataLoader(ds, batch_size=None, num_workers=args.workers, pin_memory=True,
                        persistent_workers=False)
    wl_info: dict = {}
    if args.arch == "wl":
        cfg.update({"arch": "wl", "feats": args.feats, "hidden": args.hidden})
        model = build_net(cfg)
        wl_info = {"init": args.init, "trunk_lr": args.trunk_lr,
                   "freeze_steps": args.freeze_steps}
        if args.init:
            wl_info.update({"init_sha256": sha256_file(args.init),
                            "init_tensors": len(load_wl_trunk(model, args.init))})
        model = model.to(device)
        log_scale = nn.Parameter(torch.tensor(math.log(10.0), device=device))
        trunk = model.trunk_parameters()
        in_trunk = {id(p) for p in trunk}
        head = [p for p in model.parameters() if p.requires_grad and id(p) not in in_trunk]
        opt = torch.optim.AdamW(
            [{"params": trunk, "weight_decay": args.weight_decay,
              "lr": args.trunk_lr if args.trunk_lr > 0 else args.lr},
             {"params": head, "weight_decay": args.weight_decay, "lr": args.lr},
             {"params": [log_scale], "weight_decay": 0.0, "lr": args.lr}])

        def base(s: int) -> float:
            return lr_factor(s, args.steps, args.warmup)

        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, [lambda s: 0.0 if s < args.freeze_steps else base(s), base, base])
    else:
        model = StyleNet(args.channels, args.blocks, args.dim).to(device)
        log_scale = nn.Parameter(torch.tensor(math.log(10.0), device=device))
        opt = torch.optim.AdamW([{"params": model.parameters(), "weight_decay": args.weight_decay},
                                 {"params": [log_scale], "weight_decay": 0.0}], lr=args.lr)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: lr_factor(s, args.steps, args.warmup))
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema), use_buffers=True)

    def forward(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
        p, g, k = x.shape[:3]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            v = net(x.reshape(p * g * k, PLANES, 19, 19).float())
        return F.normalize(v.float().reshape(p, g, k, -1).mean(2), dim=-1)

    def validate() -> dict[str, float]:
        """Held-out players, with the EMA weights (what is saved) and the current weights."""
        row = {}
        for tag, net in (("val", ema), ("val_raw", model)):
            net.eval()
            with torch.no_grad():
                out = [ge2e_loss(forward(net, b.to(device)), log_scale.exp())
                       for b in val_batches]
            net.train()
            row[f"{tag}_loss"] = float(np.mean([o[0].item() for o in out]))
            row[f"{tag}_acc"] = float(np.mean([o[1].item() for o in out]))
        return row

    history = []
    saved: dict[str, str] = {}
    t0 = time.time()
    loss_sum, acc_sum, n = 0.0, 0.0, 0
    model.train()
    for step, x in enumerate(loader, 1):
        loss, acc = ge2e_loss(forward(model, x.to(device, non_blocking=True)), log_scale.exp())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        ema.update_parameters(model)
        if step in save_at:
            part = run / f"checkpoint_{save_at[step]}.pth"
            torch.save({"config": cfg, "state_dict": ema.module.state_dict(), "step": step}, part)
            saved[part.name] = sha256_file(part)
        loss_sum, acc_sum, n = loss_sum + loss.item(), acc_sum + acc.item(), n + 1
        if step % args.log_every == 0 or step == args.steps:
            row = {"step": step, "loss": loss_sum / n, "acc": acc_sum / n,
                   "scale": float(log_scale.detach().exp()), "minutes": (time.time() - t0) / 60,
                   **validate()}
            history.append(row)
            print("  " + " ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                                  for k, v in row.items()), flush=True)
            loss_sum, acc_sum, n = 0.0, 0.0, 0
    ckpt = run / "final_model.pth"
    torch.save({"config": cfg, "state_dict": ema.module.state_dict()}, ckpt)
    with open(run / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(history)
    write_json(run / "summary.json", {
        "run_id": run.name, "task": "player", "method": args.name, "role": args.role,
        "train_mask_sha256": mask_sha, "seed": args.seed, "config": cfg,
        "shuffle_players": args.shuffle_players, "players": len(groups),
        "held_out_players": len(val_groups), "final": history[-1],
        "objectives": {"mask_rate": args.mask_rate, "mask_span": args.mask_span,
                       "hard_share": args.hard_share, "hard_group": args.hard_group,
                       "hard_k": HARD_K, "hard_top": HARD_TOP, "span_rate": args.span_rate,
                       "span_lo": args.span_lo, "span_hi": args.span_hi, **look_alike},
        "minutes": (time.time() - t0) / 60,
        **({"wl": wl_info} if args.arch == "wl" else {}),
        "checkpoints": {**saved, ckpt.name: sha256_file(ckpt)}})
    print(f"run dir {run}")
    return 0


class StylePlayer:
    """Bench predictor. Game vectors are cached."""

    task = "player"

    def __init__(self, checkpoint: str, batch: int = 4096, processes: int = 8) -> None:
        self.checkpoint, self.batch, self.processes = checkpoint, batch, processes
        ck = torch.load(checkpoint, map_location="cpu")
        self.cfg = ck["config"]
        self.lo, self.hi = self.cfg["lo"], self.cfg["lo"] + self.cfg["span"]
        self.name = "pa"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_net(self.cfg)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval().to(self.device)
        self.cache: dict[tuple[str, str], np.ndarray] = {}

    def params(self) -> dict[str, object]:
        return {"checkpoint": self.checkpoint, "checkpoint_sha256": sha256_file(self.checkpoint),
                **{k: self.cfg[k] for k in (*ARCH, "arch", "feats", "hidden") if k in self.cfg}}

    def _vectors(self, windows: np.ndarray) -> np.ndarray:
        if len(windows) == 0:
            return np.zeros(self.cfg["dim"])
        with torch.no_grad():
            v = torch.cat([self.model(torch.from_numpy(windows[i:i + self.batch])
                                      .to(self.device).float())
                           for i in range(0, len(windows), self.batch)])
        v = v.double().mean(0).cpu().numpy()
        return v / max(np.linalg.norm(v), 1e-12)

    def _embed_games(self, jobs: list[tuple[str, str]]) -> None:
        todo = sorted({j for j in jobs if j not in self.cache})
        args = [(s, c, self.lo, self.hi) for s, c in todo]
        if self.processes <= 1:
            for job, a in zip(todo, args):
                self.cache[job] = self._vectors(style_windows_job(a))
            return
        # forkserver: forking a process that already runs CUDA threads can deadlock
        ctx = multiprocessing.get_context("forkserver")
        with ctx.Pool(self.processes) as pool:
            for job, w in zip(todo, pool.imap(style_windows_job, args, chunksize=16)):
                self.cache[job] = self._vectors(w)

    def _set(self, jobs: list[tuple[str, str]]) -> np.ndarray:
        v = np.mean([self.cache[j] for j in jobs], axis=0)
        return v / max(np.linalg.norm(v), 1e-12)

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], list[str], np.ndarray]]:
        out = {}
        for pool, games in inp.candidates.items():
            qs = inp.questions[pool]
            self._embed_games([(g.sgf, g.color) for g in games]
                              + [(s, c) for q in qs for s, c in zip(q.sgfs, q.colors)])
            by_cand: dict[str, list[tuple[str, str]]] = defaultdict(list)
            for g in games:
                by_cand[g.player_id].append((g.sgf, g.color))
            cands = sorted(by_cand)
            cand_vec = np.stack([self._set(by_cand[c]) for c in cands])
            q_vec = np.stack([self._set(list(zip(q.sgfs, q.colors))) for q in qs])
            out[pool] = (cands, [q.question_id for q in qs], q_vec @ cand_vec.T)
        return out


if __name__ == "__main__":
    raise SystemExit(train())
