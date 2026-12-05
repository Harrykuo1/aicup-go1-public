"""Sequence style trainer: the style network (``player.style``) with optional parts.

``--reader transformer`` reads a game's move vectors in order; ``--encoder dual`` sees each move
through a local crop and a coarse whole board; ``--rules 1`` adds Go-rule planes. The defaults
reproduce ``player.style`` exactly (``tests/test_seqstyle.py``); bench method ``seqstyle``.

    PYTHONHASHSEED=0 uv run --locked python -m aicup_go.player.seqstyle --role M_A --seed 0
"""

from __future__ import annotations

import argparse
import csv
import math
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
from aicup_go.common.repro import derive_seed, require_hash_seed, seed_everything
from aicup_go.common.rules import (
    RULE_PLANES,
    packed_windows_job,
    rule_windows,
    rule_windows_job,
    unpack,
)
from aicup_go.common.runs import check_clean, new_run_dir, sha256_file, write_json, write_run_meta
from aicup_go.common.windows import HISTORY, PLANES, SIZE, own_moves_in
from aicup_go.models.official import ResidualBlock
from aicup_go.player.style import DEFAULTS as PA_DEFAULTS
from aicup_go.player.style import ge2e_loss, lr_factor, player_groups

DEFAULTS = {**PA_DEFAULTS, "encoder": "full", "rules": 0, "crop": 11, "thumb": 2,
            "reader": "mean", "sample": "random", "layers": 2, "heads": 4,
            "position": "abs", "zero_init": 0, "clip": 0.0}
ARCH = ("lo", "span", "moves", "channels", "blocks", "dim", "encoder", "rules", "crop", "thumb",
        "reader", "sample", "layers", "heads", "position", "zero_init")
ENCODERS = ("full", "local", "thumb", "dual", "concat")
READERS = ("mean", "transformer")
SAMPLES = ("random", "run")
POSITIONS = ("abs", "rel")
MAX_PLY = 512
# relative positions: signed ply gaps, exact up to REL_EXACT, then REL_LOG
# log-spaced buckets up to REL_MAX, each direction apart
REL_EXACT, REL_LOG, REL_MAX = 16, 8, 512
REL_BUCKETS = 2 * (REL_EXACT + REL_LOG) + 1
CHECKPOINTS = (0.25, 0.5)


def planes_of(cfg: dict) -> int:
    return PLANES + (RULE_PLANES if cfg["rules"] else 0)


def uses_full(cfg: dict) -> bool:
    return cfg["encoder"] != "local"


def uses_local(cfg: dict) -> bool:
    return cfg["encoder"] in ("local", "dual", "concat")


class Trunk(nn.Module):
    """The style network's convolutional trunk: a 3 x 3 stem (stride ``stride``), batch norm,
    residual blocks."""

    def __init__(self, planes: int, channels: int, blocks: int, stride: int = 1) -> None:
        super().__init__()
        self.conv_in = nn.Conv2d(planes, channels, 3, stride=stride, padding=1)
        self.bn_in = nn.BatchNorm2d(channels)
        self.layers = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(F.relu(self.bn_in(self.conv_in(x))))


class MoveEncoder(nn.Module):
    """Windows -> ``(N, dim)`` move vectors. ``full``: ``player.style``'s StyleNet; ``thumb``:
    the same on the whole board with stride ``thumb``; ``local``: on the crop; ``dual``: the crop
    and the thumbnail, each attending to the other once, then merged; ``concat``: the same two
    paths merged without attending to each other (the control for the attention).
    ``attend = False`` drops the attention outputs of ``dual`` at inference (a check that
    they are used)."""

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        planes, c, b = planes_of(cfg), cfg["channels"], cfg["blocks"]
        self.kind = cfg["encoder"]
        if self.kind not in ENCODERS:
            raise ValueError(f"encoder must be one of {ENCODERS}")
        if uses_full(cfg):
            self.glob = Trunk(planes, c, b, 1 if self.kind == "full" else cfg["thumb"])
        if uses_local(cfg):
            self.loc = Trunk(planes + 1, c, b)  # + the on-board plane of the crop
        self.attend = True
        if self.kind == "dual":
            self.loc_from_glob = nn.MultiheadAttention(c, cfg["heads"], batch_first=True)
            self.glob_from_loc = nn.MultiheadAttention(c, cfg["heads"], batch_first=True)
            self.norm_loc, self.norm_glob = nn.LayerNorm(c), nn.LayerNorm(c)
        self.head = nn.Linear(2 * c if self.kind in ("dual", "concat") else c, cfg["dim"])

    def forward(self, full: torch.Tensor | None, local: torch.Tensor | None) -> torch.Tensor:
        if self.kind in ("full", "thumb"):
            return self.head(self.glob(full).mean(dim=(2, 3)))
        if self.kind == "local":
            return self.head(self.loc(local).mean(dim=(2, 3)))
        g = self.glob(full).flatten(2).transpose(1, 2)  # (N, cells, C)
        loc = self.loc(local).flatten(2).transpose(1, 2)
        if self.kind == "concat":
            return self.head(torch.cat([loc.mean(1), g.mean(1)], dim=-1))
        if self.attend:
            loc2 = self.norm_loc(loc + self.loc_from_glob(loc, g, g, need_weights=False)[0])
            g2 = self.norm_glob(g + self.glob_from_loc(g, loc, loc, need_weights=False)[0])
        else:
            loc2, g2 = self.norm_loc(loc), self.norm_glob(g)
        return self.head(torch.cat([loc2.mean(1), g2.mean(1)], dim=-1))


def rel_buckets(gap: torch.Tensor) -> torch.Tensor:
    """Signed ply gaps (key minus query) -> bucket ids in ``[0, REL_BUCKETS)``."""
    a = gap.abs()
    far = REL_EXACT + 1 + (torch.log(a.clamp(min=REL_EXACT + 1).float() / REL_EXACT)
                           / math.log(REL_MAX / REL_EXACT) * REL_LOG).long().clamp(max=REL_LOG - 1)
    return torch.sign(gap) * torch.where(a <= REL_EXACT, a, far) + REL_EXACT + REL_LOG


class Reader(nn.Module):
    """``(B, K, dim)`` move vectors with their ply numbers and a validity mask -> ``(B, dim)``.
    ``mean``: the mean of the valid moves (as ``player.style``); ``transformer``: ``layers``
    pre-norm encoder layers read the moves (padding masked out), then the mean of the valid
    outputs. Positions
    (``cfg["position"]``): ``abs`` adds a learned embedding of each move's ply; ``rel`` adds a
    learned bias per head to every attention score from the signed ply gap between the two
    moves (``rel_buckets``): the order and the distance, not the ply itself.
    ``cfg["zero_init"]``: each layer's two residual branches (the attention's output
    projection, the second feed-forward layer) and the positions start at zero, so the untrained
    transformer gives exactly the mean reader's output and then learns what the order adds."""

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.kind = cfg["reader"]
        if self.kind not in READERS:
            raise ValueError(f"reader must be one of {READERS}")
        if self.kind == "transformer":
            d = cfg["dim"]
            self.position = cfg.get("position", "abs")
            if self.position not in POSITIONS:
                raise ValueError(f"position must be one of {POSITIONS}")
            self.heads = cfg["heads"]
            if self.position == "abs":
                self.pos = nn.Embedding(MAX_PLY, d)
                nn.init.normal_(self.pos.weight, std=0.02)
            layer = nn.TransformerEncoderLayer(d, cfg["heads"], 4 * d, dropout=0.0,
                                               batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, cfg["layers"],
                                                 enable_nested_tensor=False)
            if self.position == "rel":
                self.rel = nn.Embedding(REL_BUCKETS, cfg["heads"])
                nn.init.zeros_(self.rel.weight)
            if cfg.get("zero_init", 0):
                for block in self.encoder.layers:
                    for lin in (block.self_attn.out_proj, block.linear2):
                        nn.init.zeros_(lin.weight)
                        nn.init.zeros_(lin.bias)
                if self.position == "abs":
                    nn.init.zeros_(self.pos.weight)

    def tokens(self, v: torch.Tensor, ply: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``(B, K, dim)``: each move's output (the move vector itself for the mean reader)."""
        if self.kind != "transformer":
            return v
        if self.position == "abs":
            return self.encoder(v + self.pos(ply.clamp(0, MAX_PLY - 1)),
                                src_key_padding_mask=~mask).float()
        b, k = mask.shape
        bias = self.rel(rel_buckets(ply[:, None, :] - ply[:, :, None])).permute(0, 3, 1, 2)
        bias = bias.masked_fill(~mask[:, None, None, :], float("-inf")).reshape(
            b * self.heads, k, k)
        # the layers one by one, as in training: PyTorch's fused inference path reads a float
        # mask of this shape as a yes/no mask (every score masked, NaN out)
        x = v
        for block in self.encoder.layers:
            x = x + block._sa_block(block.norm1(x), bias, None)
            x = x + block._ff_block(block.norm2(x))
        return x.float()

    def forward(self, v: torch.Tensor, ply: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        v = self.tokens(v, ply, mask)
        if bool(mask.all()):
            return v.mean(1)
        m = mask.unsqueeze(-1).to(v.dtype)
        return (v * m).sum(1) / m.sum(1).clamp(min=1)


class SeqStyleNet(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.encoder = MoveEncoder(cfg)
        self.reader = Reader(cfg)

    def moves(self, full: torch.Tensor | None, local: torch.Tensor | None) -> torch.Tensor:
        """``(N, C, ...)`` uint8 windows -> ``(N, dim)`` float move vectors."""
        return self.encoder(None if full is None else full.float(),
                            None if local is None else local.float()).float()

    def forward(self, full: torch.Tensor | None, local: torch.Tensor | None, ply: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """``full`` ``(B, K, C, 19, 19)``, ``local`` ``(B, K, C, crop, crop)`` (either may be
        None when the encoder does not use it), ``ply`` and ``mask`` ``(B, K)`` -> ``(B, dim)``
        game vectors, not normalised."""
        b, k = mask.shape

        def flat(x):
            return None if x is None else x.reshape(b * k, *x.shape[2:])

        v = self.moves(flat(full), flat(local)).reshape(b, k, -1)
        return self.reader(v, ply, mask)


def game_sample(sgf: str, color: str, cfg: dict, rng: np.random.Generator
                ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    """``(full, local, ply, mask)`` of one game for training: ``moves`` windows (padded with
    zeros when a ``run`` is shorter). ``random`` draws as ``player.style``'s ``game_windows``."""
    lo, hi, k = cfg["lo"], cfg["lo"] + cfg["span"], cfg["moves"]
    rules, crop = bool(cfg["rules"]), cfg["crop"] if uses_local(cfg) else 0
    n = own_moves_in(sgf, color, lo, hi)
    if cfg["sample"] == "random":
        picks = rng.choice(n, k, replace=n < k)
        uniq, inv = np.unique(picks, return_inverse=True)
        full, local, ply = rule_windows(sgf, color, lo, hi, set(uniq.tolist()), rules, crop)
        return (full[inv], None if local is None else local[inv], ply[inv],
                np.ones(k, dtype=bool))
    start = int(rng.integers(0, n - k + 1)) if n > k else 0
    full, local, ply = rule_windows(sgf, color, lo, hi, set(range(start, start + k)), rules,
                                    crop)
    m = len(ply)
    mask = np.zeros(k, dtype=bool)
    mask[:m] = True
    if m < k:
        full = np.concatenate([full, np.zeros((k - m, *full.shape[1:]), dtype=np.uint8)])
        if local is not None:
            local = np.concatenate([local, np.zeros((k - m, *local.shape[1:]), dtype=np.uint8)])
        ply = np.concatenate([ply, np.zeros(k - m, dtype=np.int64)])
    return full, local, ply, mask


class SeqBatches(IterableDataset):
    """Whole batches of distinct players, as dicts: uint8 ``full`` ``(P, G, K, C, 19, 19)``
    and/or ``local`` ``(P, G, K, C, crop, crop)`` (only what the encoder uses), int64 ``ply``
    and bool ``mask`` ``(P, G, K)``. The random draws are ``player.style.StyleBatches``'s."""

    def __init__(self, sgfs: PackedStrings, colors: np.ndarray, groups: list[np.ndarray],
                 cfg: dict, steps: int, seed: int, stream: str = "pa-batches") -> None:
        self.sgfs, self.colors, self.groups = sgfs, colors, groups
        self.cfg, self.steps, self.seed, self.stream = cfg, steps, seed, stream

    def batch(self, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        c = self.cfg
        p, g, k, planes = c["players"], c["games"], c["moves"], planes_of(c)
        full = np.zeros((p, g, k, planes, SIZE, SIZE), np.uint8) if uses_full(c) else None
        local = (np.zeros((p, g, k, planes + 1, c["crop"], c["crop"]), np.uint8)
                 if uses_local(c) else None)
        ply = np.zeros((p, g, k), np.int64)
        mask = np.zeros((p, g, k), bool)
        for i, j in enumerate(rng.choice(len(self.groups), p, replace=False)):
            for gi, r in enumerate(rng.choice(self.groups[j], g, replace=False)):
                f, loc, pl, m = game_sample(self.sgfs[r], str(self.colors[r]), c, rng)
                if full is not None:
                    full[i, gi] = f
                if local is not None:
                    local[i, gi] = loc
                ply[i, gi], mask[i, gi] = pl, m
        out = {"ply": torch.from_numpy(ply), "mask": torch.from_numpy(mask)}
        if full is not None:
            out["full"] = torch.from_numpy(full)
        if local is not None:
            out["local"] = torch.from_numpy(local)
        return out

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        rng = np.random.default_rng(derive_seed(self.seed, self.stream, wid))
        # every step exactly once (player.style's steps // workers when they divide evenly)
        for _ in range(self.steps // nw + (wid < self.steps % nw)):
            yield self.batch(rng)


def game_vectors(model: SeqStyleNet, batch: dict[str, torch.Tensor], device: torch.device
                 ) -> torch.Tensor:
    """Normalised game vectors ``(P, G, dim)`` of a training batch."""
    mask = batch["mask"].to(device, non_blocking=True)
    p, g, k = mask.shape
    full, local = batch.get("full"), batch.get("local")
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        v = model(None if full is None else full.to(device, non_blocking=True).reshape(
                      p * g, k, *full.shape[3:]),
                  None if local is None else local.to(device, non_blocking=True).reshape(
                      p * g, k, *local.shape[3:]),
                  batch["ply"].to(device, non_blocking=True).reshape(p * g, k),
                  mask.reshape(p * g, k))
    return F.normalize(v.float().reshape(p, g, -1), dim=-1)


def run_identity(args: argparse.Namespace, mask_sha: str) -> dict:
    """What a resumed run must share with the run it continues."""
    return {"role": args.role, "seed": args.seed, "shuffle_players": args.shuffle_players,
            "config_file": str(args.config), "data": str(args.data),
            "train_mask_sha256": mask_sha, "planned_steps": args.steps}


def save_checkpoint(path: Path, cfg: dict, identity: dict, model, ema, log_scale, opt, sched,
                    step: int) -> None:
    torch.save({"config": cfg, "identity": identity, "step": step, "model": model.state_dict(),
                "ema": ema.state_dict(), "log_scale": log_scale.detach().cpu(),
                "optimizer": opt.state_dict(), "scheduler": sched.state_dict()}, path)


def train(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="train the sequence style network")
    ap.add_argument("--role", default="M_A")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="e0029")
    ap.add_argument("--shuffle-players", action="store_true", help="negative control")
    ap.add_argument("--config", default="configs/bench/v1.toml")
    ap.add_argument("--data", default="data/raw/v1.0/training")
    ap.add_argument("--runs", default="runs")
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    ap.add_argument("--stop-frac", type=float, default=1.0,
                    help="stop at this share of the planned steps (a checkpoint share)")
    ap.add_argument("--resume", default="", help="a checkpoint of this trainer to continue")
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args(argv)
    require_hash_seed()
    state = check_clean(args.allow_dirty)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {k: getattr(args, k) for k in DEFAULTS}
    if cfg["reader"] not in READERS or cfg["sample"] not in SAMPLES:
        raise SystemExit(f"--reader in {READERS}, --sample in {SAMPLES}")
    if args.stop_frac not in (*CHECKPOINTS, 1.0):
        raise SystemExit(f"--stop-frac must be one of {(*CHECKPOINTS, 1.0)}")
    resume = torch.load(args.resume, map_location="cpu") if args.resume else None
    if resume is not None and resume["config"] != cfg:
        raise SystemExit("--resume: the checkpoint was trained with other settings")

    _, corpus, mask = load_role(args.config, args.data, args.role)
    mask_sha = mask_fingerprint(mask)
    identity = run_identity(args, mask_sha)
    if resume is not None and resume.get("identity") != identity:
        raise SystemExit("--resume: the checkpoint belongs to another role, seed, data or "
                         f"control setting ({resume.get('identity')} vs {identity})")
    groups, val_groups = player_groups(corpus, mask, cfg, args.shuffle_players, args.seed)
    sgfs = PackedStrings(corpus.sgf)
    colors = np.array(corpus.color)
    del corpus
    run = new_run_dir(args.runs, "player", f"{args.name}-{args.role}-s{args.seed}")
    write_run_meta(run, vars(args), state)
    print(f"{len(groups)} training players, {len(val_groups)} held out", flush=True)

    val_ds = SeqBatches(sgfs, colors, val_groups, cfg, 0, args.seed)
    val_rng = np.random.default_rng(derive_seed(0, "pa-val-batches"))
    val_batches = [val_ds.batch(val_rng) for _ in range(8)]
    start = int(resume["step"]) if resume is not None else 0
    stop = round(args.steps * args.stop_frac)
    # a resumed run draws a fresh stream for the remaining steps
    ds = SeqBatches(sgfs, colors, groups, cfg, stop - start, args.seed,
                    "pa-batches" if start == 0 else f"e0029-resume-{start}")
    loader = DataLoader(ds, batch_size=None, num_workers=args.workers, pin_memory=True,
                        persistent_workers=False)
    model = SeqStyleNet(cfg).to(device)
    log_scale = nn.Parameter(torch.tensor(math.log(10.0), device=device))
    opt = torch.optim.AdamW([{"params": model.parameters(), "weight_decay": args.weight_decay},
                             {"params": [log_scale], "weight_decay": 0.0}], lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_factor(s, args.steps, args.warmup))
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema), use_buffers=True)
    if resume is not None:
        model.load_state_dict(resume["model"])
        ema.load_state_dict(resume["ema"])
        with torch.no_grad():
            log_scale.copy_(resume["log_scale"].to(device))
        opt.load_state_dict(resume["optimizer"])
        sched.load_state_dict(resume["scheduler"])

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

    history = []
    t0 = time.time()
    loss_sum, acc_sum, n = 0.0, 0.0, 0
    marks = {round(args.steps * f): f for f in CHECKPOINTS}
    saved = {}
    model.train()
    for step, batch in enumerate(loader, start + 1):
        loss, acc = ge2e_loss(game_vectors(model, batch, device), log_scale.exp())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.clip > 0:  # gradient clipping (off in the nested reduction)
            nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        sched.step()
        ema.update_parameters(model)
        loss_sum, acc_sum, n = loss_sum + loss.item(), acc_sum + acc.item(), n + 1
        if step % args.log_every == 0 or step == stop or step in marks:
            row = {"step": step, "loss": loss_sum / max(n, 1), "acc": acc_sum / max(n, 1),
                   "scale": float(log_scale.detach().exp()), "minutes": (time.time() - t0) / 60,
                   **validate()}
            history.append(row)
            print("  " + " ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                                  for k, v in row.items()), flush=True)
            loss_sum, acc_sum, n = 0.0, 0.0, 0
        if step in marks or step == stop:  # the end too, with the optimizer state
            path = run / f"checkpoint_{step / args.steps:g}.pth"
            save_checkpoint(path, cfg, identity, model, ema, log_scale, opt, sched, step)
            saved[path.name] = sha256_file(path)
    ckpt = run / "final_model.pth"
    torch.save({"config": cfg, "state_dict": ema.module.state_dict(),
                "raw_state_dict": model.state_dict(), "step": stop}, ckpt)
    with open(run / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(history)
    resume_cmd = (f"PYTHONHASHSEED=0 uv run --locked python -m aicup_go.player.seqstyle "
                  f"--role {args.role} --seed {args.seed} --name {args.name}-res "
                  f"--config {args.config} --data {args.data} --runs {args.runs} "
                  + ("--shuffle-players " if args.shuffle_players else "")
                  + " ".join(f"--{k.replace('_', '-')} {v}" for k, v in cfg.items())
                  + f" --resume {run}/checkpoint_{args.stop_frac:g}.pth")
    write_json(run / "summary.json", {
        "run_id": run.name, "task": "player", "method": args.name, "role": args.role,
        "train_mask_sha256": mask_sha, "seed": args.seed, "config": cfg,
        "shuffle_players": args.shuffle_players, "players": len(groups),
        "held_out_players": len(val_groups), "planned_steps": args.steps, "steps": stop,
        "identity": identity,
        "resumed_from": args.resume or None, "final": history[-1],
        "minutes": (time.time() - t0) / 60,
        "resume_command": resume_cmd if stop < args.steps else None,
        "checkpoints": {ckpt.name: sha256_file(ckpt), **saved}})
    print(f"run dir {run}")
    return 0


class SeqStylePlayer:
    """Bench predictor (method ``seqstyle``). Game vectors are cached. ``raw``: use the current
    (not the EMA) weights of a short run.

    The transformer reads a game as in training, in full windows of ``moves`` consecutive own
    moves: ``infer="slide"`` (the default) reads every window position, gives each
    move the mean of its outputs over the windows that hold it and averages the moves (each
    move counts once, as for the mean reader); ``"chunks"`` reads consecutive chunks (the last
    one shorter) and averages them by size. Checks that leave the weights alone:
    ``window`` (1: every move read alone), ``lo``/``span`` (another range of plies, e.g. 60/120
    for plies 61-180), ``ablate`` (``"ladder"``: the ko and ladder planes zeroed; ``"libs"``:
    every stone moved to the 3+ liberty planes; ``"attn"``: the two paths' attention dropped)."""

    task = "player"
    ABLATIONS = (None, "ladder", "libs", "attn")
    INFER = ("slide", "chunks")

    def __init__(self, checkpoint: str, batch: int = 4096, processes: int = 8,
                 raw: bool = False, infer: str = "slide", window: int = 0,
                 lo: int | None = None, span: int | None = None,
                 ablate: str | None = None) -> None:
        if ablate not in self.ABLATIONS or infer not in self.INFER:
            raise ValueError(f"ablate in {self.ABLATIONS}, infer in {self.INFER}")
        self.checkpoint, self.batch, self.processes, self.raw = (checkpoint, int(batch),
                                                                 int(processes), bool(raw))
        ck = torch.load(checkpoint, map_location="cpu")
        self.cfg = ck["config"]
        self.infer, self.ablate = infer, ablate
        self.window = int(window) or int(self.cfg["moves"])
        self.lo = self.cfg["lo"] if lo is None else int(lo)
        self.hi = self.lo + (self.cfg["span"] if span is None else int(span))
        self.name = "seqstyle"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SeqStyleNet(self.cfg)
        self.model.load_state_dict(ck["raw_state_dict" if raw else "state_dict"])
        self.model.eval().to(self.device)
        if ablate == "attn":
            if self.cfg["encoder"] != "dual":
                raise ValueError("ablate='attn' needs the dual encoder")
            self.model.encoder.attend = False
        if ablate in ("ladder", "libs") and not self.cfg["rules"]:
            raise ValueError(f"ablate={ablate!r} needs the rule planes")
        self.cache: dict[tuple[str, str], np.ndarray] = {}

    def params(self) -> dict[str, object]:
        return {"checkpoint": self.checkpoint, "checkpoint_sha256": sha256_file(self.checkpoint),
                "raw": self.raw, **{k: self.cfg.get(k) for k in ARCH}, "infer": self.infer,
                "window": self.window, "read_lo": self.lo, "read_hi": self.hi,
                "ablate": self.ablate}

    def _ablated(self, x: np.ndarray | None) -> np.ndarray | None:
        if x is None or self.ablate not in ("ladder", "libs"):
            return x
        x = x.copy()
        r = PLANES  # the rule planes: own 1/2/3+ liberties, the same for the opponent, ko,
        if self.ablate == "ladder":  # and three ladder planes
            x[:, r + 6:r + 10] = 0
        else:
            own, opp = x[:, HISTORY - 1].copy(), x[:, 2 * HISTORY - 1].copy()
            x[:, r:r + 6] = 0
            x[:, r + 2], x[:, r + 5] = own, opp
        return x

    def vectors(self, games: list[tuple[np.ndarray, np.ndarray | None, np.ndarray]]
                ) -> list[np.ndarray]:
        """Normalised game vectors from all their windows ``(full, local, ply)``. The moves of
        many games go through the encoder together (the encoder treats moves independently in
        eval mode); the mean reader then averages each game's moves; the transformer reads
        each game as described in the class."""
        use_full, use_local = uses_full(self.cfg), uses_local(self.cfg)
        sizes = [len(g[2]) for g in games]
        out = [np.zeros(self.cfg["dim"]) for _ in games]
        if sum(sizes) == 0:
            return out
        with torch.no_grad():
            full = self._ablated(np.concatenate([g[0] for g in games])) if use_full else None
            local = self._ablated(np.concatenate([g[1] for g in games])) if use_local else None
            v = torch.cat([self.model.moves(
                torch.from_numpy(full[i:i + self.batch]).to(self.device) if use_full else None,
                torch.from_numpy(local[i:i + self.batch]).to(self.device) if use_local
                else None) for i in range(0, sum(sizes), self.batch)])
            if self.cfg["reader"] == "mean":  # the mean over all moves
                vec = [x.double().mean(0).cpu().numpy() if len(x) else None
                       for x in torch.split(v, sizes)]
            elif self.infer == "chunks":
                vec = self._chunks(v, games, sizes)
            else:
                vec = self._slide(v, games, sizes)
        for gi, x in enumerate(vec):
            if x is not None:
                out[gi] = x / max(np.linalg.norm(x), 1e-12)
        return out

    def _windows(self, sizes: list[int], starts_of) -> tuple[np.ndarray, np.ndarray]:
        """Row indices into the concatenated moves, ``(windows, K)``, and their mask."""
        k, rows, masks, offset = self.window, [], [], 0
        for n in sizes:
            for a in starts_of(n):
                m = min(k, n - a)
                rows.append(offset + a + np.minimum(np.arange(k), m - 1))
                masks.append(np.arange(k) < m)
            offset += n
        return np.array(rows, dtype=np.int64).reshape(-1, k), np.array(masks).reshape(-1, k)

    def _read(self, v: torch.Tensor, ply: torch.Tensor, rows: np.ndarray, mask: np.ndarray
              ) -> torch.Tensor:
        """The reader's per-move outputs ``(windows, K, dim)``, in pieces."""
        outs = []
        for i in range(0, len(rows), 2048):
            r = torch.from_numpy(rows[i:i + 2048]).to(self.device)
            m = torch.from_numpy(mask[i:i + 2048]).to(self.device)
            outs.append(self.model.reader.tokens(v[r], ply[r], m).double())
        return torch.cat(outs)

    def _chunks(self, v, games, sizes) -> list[np.ndarray | None]:
        k = self.window
        ply = torch.from_numpy(np.concatenate([g[2] for g in games])).to(self.device)
        rows, mask = self._windows(sizes, lambda n: range(0, n, k))
        t = self._read(v, ply, rows, mask)
        mt = torch.from_numpy(mask).to(self.device).unsqueeze(-1).double()
        read = ((t * mt).sum(1) / mt.sum(1)).cpu().numpy()  # each chunk's mean
        weight = mask.sum(1)
        vec, i = [], 0
        for n in sizes:
            c = -(-n // k) if n else 0
            vec.append((read[i:i + c] * weight[i:i + c, None]).sum(0) / n if n else None)
            i += c
        return vec

    def _slide(self, v, games, sizes) -> list[np.ndarray | None]:
        k = self.window
        ply = torch.from_numpy(np.concatenate([g[2] for g in games])).to(self.device)
        rows, mask = self._windows(sizes, lambda n: range(max(n - k, 0) + 1) if n else range(0))
        t = self._read(v, ply, rows, mask)
        keep = torch.from_numpy(mask.reshape(-1)).to(self.device)
        target = torch.from_numpy(rows.reshape(-1)).to(self.device)[keep]
        acc = torch.zeros(len(v), t.shape[-1], dtype=torch.float64, device=self.device)
        cnt = torch.zeros(len(v), dtype=torch.float64, device=self.device)
        acc.index_add_(0, target, t.reshape(-1, t.shape[-1])[keep])
        cnt.index_add_(0, target, torch.ones(len(target), dtype=torch.float64,
                                              device=self.device))
        per_move = (acc / cnt.clamp(min=1).unsqueeze(-1)).cpu().numpy()
        return [x.mean(0) if len(x) else None for x in np.split(per_move, np.cumsum(sizes)[:-1])]

    def _embed_games(self, jobs: list[tuple[str, str]]) -> None:
        todo = sorted({j for j in jobs if j not in self.cache})
        crop = self.cfg["crop"] if uses_local(self.cfg) else 0
        args = [(s, c, self.lo, self.hi, bool(self.cfg["rules"]), crop) for s, c in todo]
        buf_jobs, buf, count = [], [], [0]

        def flush() -> None:
            for job, vec in zip(buf_jobs, self.vectors(buf)):
                self.cache[job] = vec
            buf_jobs.clear()
            buf.clear()
            count[0] = 0

        def take(job, windows) -> None:
            buf_jobs.append(job)
            buf.append(windows)
            count[0] += len(windows[2])
            if count[0] >= self.batch:
                flush()

        if self.processes <= 1:
            for job, a in zip(todo, args):
                take(job, rule_windows_job(a))
        else:
            # forkserver: forking a process that already runs CUDA threads can deadlock
            ctx = multiprocessing.get_context("forkserver")
            with ctx.Pool(self.processes) as pool:
                for job, (f, loc, ply) in zip(todo, pool.imap(packed_windows_job, args,
                                                              chunksize=16)):
                    take(job, (unpack(f), unpack(loc), ply))
        flush()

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
