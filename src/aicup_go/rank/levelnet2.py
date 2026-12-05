"""A level-conditioned move model for `rank`: P(move | position, level) for every level at once.

A level embedding modulates the trunk's features (as Maia-2 does for chess); a per-player
embedding absorbs personal habits in training only. A question scores (own + w * opponent) / T,
w and T fitted on held-out players; ``fit-both`` gives a ``rank.levelnet`` network that scoring.

    PYTHONHASHSEED=0 uv run --locked python -m aicup_go.rank.levelnet2 train --role M_A --seed 0
"""

from __future__ import annotations

import argparse
import csv
import json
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
from aicup_go.bench.scoring import LEVEL_INDEX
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
from aicup_go.common.windows import own_moves_in, style_windows, style_windows_job
from aicup_go.models.official import ResidualBlock
from aicup_go.player.style import lr_factor
from aicup_go.rank.insurance import calibrate, insured_logits, load_held
from aicup_go.rank.levelnet import (
    ALL,
    IN_PLANES,
    N_LEVELS,
    SIZES,
    T_GRID,
    LevelNet,
    is_held_out,
    split_windows,
)

W_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
DEFAULTS = {"games": 128, "moves": 8, "steps": 30_000, "lr": 1e-3, "weight_decay": 1e-4,
            "warmup": 1000, "ema": 0.999, "channels": 96, "blocks": 8, "level_dim": 32,
            "player_dim": 16, "player_drop": 0.5, "player_l2": 1e-3, "workers": 12,
            "val_players": 0.05, "val_games": 20}


def opponent(color: str) -> str:
    return "W" if color == "B" else "B"


class LevelNet2(nn.Module):
    """``(N, IN_PLANES, 19, 19)`` -> ``(N, 362)`` move logits for one level per row
    (``all_levels``: ``(N, levels, 362)`` without the player part)."""

    def __init__(self, channels: int = 96, blocks: int = 8, level_dim: int = 32,
                 players: int = 0, player_dim: int = 16) -> None:
        super().__init__()
        self.conv_in = nn.Conv2d(IN_PLANES, channels, 3, padding=1)
        self.bn_in = nn.BatchNorm2d(channels)
        self.layers = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])
        self.level = nn.Embedding(N_LEVELS, level_dim)
        self.film_level = nn.Linear(level_dim, 2 * channels)
        nn.init.zeros_(self.film_level.weight)  # every level starts from the shared model
        nn.init.zeros_(self.film_level.bias)
        self.player = nn.Embedding(players, player_dim) if players and player_dim else None
        self.film_player = (nn.Linear(player_dim, 2 * channels, bias=False)
                            if self.player is not None else None)
        if self.film_player is not None:
            nn.init.zeros_(self.film_player.weight)
        self.point = nn.Conv2d(channels, 1, 1)
        self.passes = nn.Linear(channels, 1)

    def trunk(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(F.relu(self.bn_in(self.conv_in(x))))

    def head(self, h: torch.Tensor, mod: torch.Tensor) -> torch.Tensor:
        g, b = mod.chunk(2, dim=1)
        z = F.relu(h * (1 + g[:, :, None, None]) + b[:, :, None, None])
        return torch.cat([self.point(z).flatten(1), self.passes(z.mean(dim=(2, 3)))], dim=1)

    def forward(self, x: torch.Tensor, level: torch.Tensor,
                player: torch.Tensor | None = None,
                keep: torch.Tensor | None = None) -> torch.Tensor:
        mod = self.film_level(self.level(level))
        if player is not None and self.player is not None:
            p = self.player(player)
            if keep is not None:
                p = p * keep[:, None]
            mod = mod + self.film_player(p)
        return self.head(self.trunk(x), mod)

    def all_levels(self, x: torch.Tensor) -> torch.Tensor:
        h = self.trunk(x)
        mods = self.film_level(self.level.weight)
        return torch.stack([self.head(h, mods[lv].expand(len(x), -1))
                            for lv in range(N_LEVELS)], dim=1)


class PlayerBatches(IterableDataset):
    """As ``levelnet.LevelBatches``: a level, one of its games, random own moves; plus the
    player index of every position."""

    def __init__(self, sgfs: PackedStrings, colors: np.ndarray, by_level: list[np.ndarray],
                 player_of: np.ndarray, cfg: dict, steps: int, seed: int, start: int = 0,
                 stream: int = 1) -> None:
        self.sgfs, self.colors, self.by_level, self.player_of = sgfs, colors, by_level, player_of
        self.cfg, self.steps, self.seed = cfg, steps, seed
        self.start, self.stream = start, stream

    def game(self, rng: np.random.Generator, level: int) -> tuple[np.ndarray, int]:
        k = self.cfg["moves"]
        while True:
            r = self.by_level[level][rng.integers(len(self.by_level[level]))]
            sgf, color = self.sgfs[r], str(self.colors[r])
            n = own_moves_in(sgf, color, 0, ALL)
            if n == 0:
                continue
            picks = rng.choice(n, k, replace=n < k)
            uniq, inv = np.unique(picks, return_inverse=True)
            w = style_windows(sgf, color, 0, ALL, picks=set(uniq.tolist()))
            if len(w) == len(uniq):
                return w[inv], int(self.player_of[r])

    def batch(self, rng: np.random.Generator) -> tuple[torch.Tensor, ...]:
        levels = rng.integers(0, N_LEVELS, self.cfg["games"])
        games = [self.game(rng, int(lv)) for lv in levels]
        x, t = split_windows(np.concatenate([g[0] for g in games]))
        k = self.cfg["moves"]
        lv = np.repeat(levels, k).astype(np.int64)
        pl = np.repeat([g[1] for g in games], k).astype(np.int64)
        keep = (rng.random(len(pl)) >= self.cfg["player_drop"]).astype(np.float32)
        return (torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(t),
                torch.from_numpy(lv), torch.from_numpy(pl), torch.from_numpy(keep))

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        if self.stream == 2:  # one generator per batch: restartable (aicup_go.common.resume)
            for j in batch_indices(self.start, self.steps, wid, nw):
                yield self.batch(np.random.default_rng(derive_seed(self.seed, "rbnet2-batch", j)))
            return
        rng = np.random.default_rng(derive_seed(self.seed, "rbnet2-batches", wid))
        for _ in range(self.steps // nw):
            yield self.batch(rng)


def level_loglik(net: nn.Module, windows: np.ndarray, device: torch.device,
                 batch: int = 2048) -> np.ndarray:
    """``(moves, levels)`` log P(move played | position, level) for v1 or v2 networks."""
    x, t = split_windows(windows)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + batch])).to(device).float()
            logits = net.all_levels(xb) if isinstance(net, LevelNet2) else net(xb)
            logp = F.log_softmax(logits.float(), dim=2)
            idx = torch.from_numpy(t[i:i + batch]).to(device)[:, None, None].expand(
                -1, logp.shape[1], 1)
            out.append(logp.gather(2, idx)[:, :, 0].double().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, N_LEVELS))


def game_sums(net: nn.Module, sgf: str, color: str, device: torch.device) -> np.ndarray:
    """``(2, levels)``: summed log-likelihoods of the player's moves and the opponent's."""
    out = np.zeros((2, N_LEVELS))
    for i, c in enumerate((color, opponent(color))):
        w = style_windows(sgf, c, 0, ALL)
        if len(w):
            out[i] = level_loglik(net, w, device).sum(axis=0)
    return out


def fit_both(sums: dict[int, np.ndarray], owner: dict[int, str], level: dict[str, int],
             seed: int, w_grid: Sequence[float] = W_GRID) -> tuple[float, float, dict]:
    """(w, T) minimising the log loss of simulated questions (disjoint groups of k games of one
    held-out player, k in SIZES): score = (own + w * opponent) / T."""
    by_player: dict[str, list[int]] = defaultdict(list)
    for g, p in owner.items():
        by_player[p].append(g)
    own, opp, truth = [], [], []
    for k in SIZES:
        for p in sorted(by_player):
            gs = by_player[p]
            order = np.random.default_rng(derive_seed(seed, "rbnet2-T", k, p)).permutation(len(gs))
            for i in range(len(gs) // k):
                chunk = [gs[j] for j in order[i * k:(i + 1) * k]]
                own.append(sum(sums[g][0] for g in chunk))
                opp.append(sum(sums[g][1] for g in chunk))
                truth.append(level[p])
    if not own:
        return 0.0, 1.0, {"questions": 0, "nll": None}
    return _grid_fit(np.array(own), np.array(opp), np.array(truth), w_grid)


def _grid_fit(own_a: np.ndarray, opp_a: np.ndarray, y: np.ndarray, w_grid: Sequence[float]
              ) -> tuple[float, float, dict]:
    best = (np.inf, 0.0, 1.0)
    for w in w_grid:
        s = own_a + w * opp_a
        for temp in T_GRID:
            z = s / temp
            z = z - z.max(axis=1, keepdims=True)
            nll = float(-(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(axis=1))).mean())
            if nll < best[0]:
                best = (nll, float(w), float(temp))
    return best[1], best[2], {"questions": len(y), "nll": round(best[0], 4)}


def exam_groups(owner: dict[int, str], colour: dict[int, str], k: int, seed: int
                ) -> list[tuple[str, list[int]]]:
    """Disjoint groups of ``k`` games of one player in one colour (the exam's shape)."""
    by: dict[tuple[str, str], list[int]] = defaultdict(list)
    for g in sorted(owner):
        by[(owner[g], colour[g])].append(g)
    out = []
    for p, c in sorted(by):
        gs = by[(p, c)]
        order = np.random.default_rng(derive_seed(seed, "rbnet2-sized", k, p, c)).permutation(
            len(gs))
        out += [(p, [gs[j] for j in order[i * k:(i + 1) * k]]) for i in range(len(gs) // k)]
    return out


def fit_both_sized(sums: dict[int, np.ndarray], owner: dict[int, str], colour: dict[int, str],
                   level: dict[str, int], seed: int, w_grid: Sequence[float] = W_GRID,
                   sizes: Sequence[int] = SIZES) -> dict[int, tuple[float, float, dict]]:
    """``fit_both`` for every question size on its own, on exam-shaped questions."""
    out = {}
    for k in sizes:
        groups = exam_groups(owner, colour, k, seed)
        if not groups:
            out[k] = (0.0, 1.0, {"questions": 0, "nll": None})
            continue
        own = np.array([sum(sums[g][0] for g in gs) for _, gs in groups])
        opp = np.array([sum(sums[g][1] for g in gs) for _, gs in groups])
        out[k] = _grid_fit(own, opp, np.array([level[p] for p, _ in groups]), w_grid)
    return out


def sized_params(sized: dict[int, tuple[float, float]], n: int) -> tuple[float, float]:
    """(w, T) for a question of ``n`` games: linear between the fitted sizes, the end sizes
    beyond them."""
    ks = sorted(sized)
    ws, ts = [sized[k][0] for k in ks], [sized[k][1] for k in ks]
    return float(np.interp(n, ks, ws)), float(np.interp(n, ks, ts))


def held_out_sums(net: nn.Module, corpus_rows: dict[str, list[int]], sgfs: PackedStrings,
                  colors: np.ndarray, device: torch.device) -> tuple[dict, dict]:
    sums, owner = {}, {}
    for p, rows in corpus_rows.items():
        for r in rows:
            sums[r] = game_sums(net, sgfs[r], str(colors[r]), device)
            owner[r] = p
    return sums, owner


def _role_split(args, split: dict, val_games: int):
    """``split``: a network config with the held-out rule (``val_players``, maybe ``fold``)."""
    _, corpus, mask = load_role(args.config, args.data, args.role)
    rows_by_player: dict[str, list[int]] = defaultdict(list)
    for r in np.flatnonzero(mask):
        rows_by_player[corpus.player_id[r]].append(int(r))
    players = sorted(rows_by_player)
    level = {p: LEVEL_INDEX[corpus.level[rows_by_player[p][0]]] for p in players}
    val = [p for p in players if is_held_out(p, split)]
    train_players = [p for p in players if not is_held_out(p, split)]
    val_rows = {p: sorted(rows_by_player[p])[:val_games] for p in val}
    sgfs = PackedStrings(corpus.sgf)
    colors = np.array(corpus.color)
    return corpus, mask, rows_by_player, level, train_players, val_rows, sgfs, colors


def train(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(description="train the level-conditioned move model")
    ap.add_argument("--role", default="M_A")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="rb-net2")
    ap.add_argument("--config", default="configs/bench/v1.toml")
    ap.add_argument("--data", default="data/raw/v1.0/training")
    ap.add_argument("--runs", default="runs")
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--allow-dirty", action="store_true")
    add_arguments(ap)
    args = ap.parse_args(argv)
    validate_arguments(args)
    require_hash_seed()
    state = check_clean(args.allow_dirty)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {k: getattr(args, k) for k in DEFAULTS}
    if args.resume:
        check_resume(Path(args.resume), vars(args), state, env_snapshot())
    corpus, mask, rows_by_player, level, train_players, val_rows, sgfs, colors = _role_split(
        args, {"val_players": args.val_players}, args.val_games)
    mask_sha = mask_fingerprint(mask)
    pindex = {p: i for i, p in enumerate(train_players)}
    player_of = np.full(len(corpus), -1, dtype=np.int64)
    for p in train_players:
        player_of[rows_by_player[p]] = pindex[p]
    by_level = [np.array([r for p in train_players if level[p] == lv for r in rows_by_player[p]])
                for lv in range(N_LEVELS)]
    del corpus
    if args.resume:
        run = Path(args.resume)
    else:
        run = new_run_dir(args.runs, "rank", f"{args.name}-{args.role}-s{args.seed}")
        write_run_meta(run, vars(args), state)
    print(f"{len(train_players)} training players, {len(val_rows)} held out", flush=True)

    val_by_level = [np.array([r for p in val_rows if level[p] == lv for r in val_rows[p]])
                    for lv in range(N_LEVELS)]
    val_player_of = np.zeros(len(player_of), dtype=np.int64)  # unused: the player part is off
    val_ds = PlayerBatches(sgfs, colors, val_by_level, val_player_of, cfg, 0, args.seed)
    val_rng = np.random.default_rng(derive_seed(0, "rbnet2-val-batches"))
    val_batches = [val_ds.batch(val_rng) for _ in range(8)]
    players = len(train_players) if args.player_dim else 0
    model = LevelNet2(args.channels, args.blocks, args.level_dim, players,
                      args.player_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, args.steps, args.warmup))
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
        start, history, elapsed, window = (saved["step"], saved["history"], saved["minutes"],
                                           saved["window"])
        print(f"resumed {run} at step {start}", flush=True)
    loader = DataLoader(PlayerBatches(sgfs, colors, by_level, player_of, cfg, args.steps,
                                      args.seed, start, args.stream),
                        batch_size=None, num_workers=args.workers, pin_memory=True,
                        generator=loader_generator(args.seed, args.stream))

    def loss_acc(net, x, t, lv, pl, keep, use_player: bool):
        x, t, lv, pl, keep = (a.to(device, non_blocking=True) for a in (x, t, lv, pl, keep))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = net(x.float(), lv, pl if use_player else None, keep if use_player else None)
        logits = logits.float()
        loss = F.cross_entropy(logits, t)
        if use_player and net.player is not None:
            loss = loss + args.player_l2 * (net.player(pl) ** 2).sum(dim=1).mean()
        return loss, (logits.argmax(1) == t).float().mean()

    def validate() -> dict[str, float]:
        row = {}
        for tag, net in (("val", ema.module), ("val_raw", model)):
            net.eval()
            with torch.no_grad():
                out = [loss_acc(net, *b, use_player=False) for b in val_batches]
            net.train()
            row[f"{tag}_loss"] = float(np.mean([o[0].item() for o in out]))
            row[f"{tag}_acc"] = float(np.mean([o[1].item() for o in out]))
        return row

    t0 = time.time()
    loss_sum, acc_sum, n = window
    model.train()
    for step, batch in enumerate(loader, start + 1):
        loss, acc = loss_acc(model, *batch, use_player=True)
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
            ck.save(step=step, model=model.state_dict(), ema=ema.state_dict(),
                    opt=opt.state_dict(), sched=sched.state_dict(), history=history,
                    window=(loss_sum, acc_sum, n), minutes=elapsed + (time.time() - t0) / 60)
            reason = ck.stop_requested()
            if reason:
                ck.log_segment(start, step, reason, state["commit"])
                print(f"paused at step {step} ({reason}); continue with --resume {run}",
                      flush=True)
                return PAUSED
    if args.checkpoint_every:
        ck.log_segment(start, args.steps, "finished", state["commit"])

    net = ema.module.eval()
    sums, owner = held_out_sums(net, val_rows, sgfs, colors, device)
    w, temperature, info = fit_both(sums, owner, level, args.seed)
    own_only = fit_both({g: s * np.array([[1.0], [0.0]]) for g, s in sums.items()}, owner,
                        level, args.seed)
    ckpt = run / "final_model.pth"
    torch.save({"kind": "v2", "config": cfg, "players": players, "state_dict": net.state_dict(),
                "temperature": temperature, "w_opp": w}, ckpt)
    with open(run / "history.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(history[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(history)
    write_json(run / "summary.json", {
        "run_id": run.name, "task": "rank", "method": args.name, "role": args.role,
        "train_mask_sha256": mask_sha, "seed": args.seed, "config": cfg,
        "players": len(train_players), "held_out_players": len(val_rows),
        "final": history[-1], "w_opp": w, "temperature": temperature, "fit": info,
        "fit_own_only": {"temperature": own_only[1], **own_only[2]},
        "minutes": elapsed + (time.time() - t0) / 60, "stream": args.stream,
        "checkpoints": {ckpt.name: sha256_file(ckpt)}})
    print(f"w_opp {w}, temperature {temperature:.3g}, held-out nll {info['nll']} "
          f"(own moves only {own_only[2]['nll']}); run dir {run}")
    return 0


def fit_v1_both(argv: Sequence[str]) -> int:
    """Opponent scoring for a trained ``rank.levelnet`` network (v1): fit w and T on its
    held-out players."""
    ap = argparse.ArgumentParser(description="fit opponent scoring for a rank.levelnet network")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--w-max", type=float, default=1.0,
                    help="largest opponent weight tried, in steps of 0.25")
    ap.add_argument("--name", default="both", help="run name: <method>-<name>-<role>-s<seed>")
    ap.add_argument("--sized", action="store_true",
                    help="exam-shaped questions (one colour), a (w, T) per size")
    ap.add_argument("--save-held-out", action="store_true",
                    help="also save the held-out games' sums (held_out_sums.npz) without the "
                         "per-size fit; the checkpoint is unchanged")
    ap.add_argument("--val-games", type=int, default=0,
                    help="games per held-out player (0: the network's own setting)")
    ap.add_argument("--config", default="configs/bench/v1.toml")
    ap.add_argument("--data", default="data/raw/v1.0/training")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args(argv)
    require_hash_seed()
    state = check_clean(args.allow_dirty)
    w_grid = tuple(0.25 * i for i in range(round(args.w_max / 0.25) + 1))
    src = Path(args.checkpoint)
    meta = json.loads((src.parent / "summary.json").read_text(encoding="utf-8"))
    args.role = meta["role"]
    # deterministic kernels before any CUDA work
    seed_everything(meta.get("seed", 0))
    ck = torch.load(src, map_location="cpu")
    cfg = ck["config"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = LevelNet(cfg["channels"], cfg["blocks"])
    net.load_state_dict(ck["state_dict"])
    net.eval().to(device)
    corpus, mask, _, level, _, val_rows, sgfs, colors = _role_split(
        args, cfg, args.val_games or cfg["val_games"])
    if mask_fingerprint(mask) != meta["train_mask_sha256"]:
        raise SystemExit("the checkpoint was trained on a different split")
    del corpus
    t0 = time.time()
    sums, owner = held_out_sums(net, val_rows, sgfs, colors, device)
    w, temperature, info = fit_both(sums, owner, level, meta.get("seed", 0), w_grid)
    sized = {}
    if args.sized:
        colour = {g: str(colors[g]) for g in owner}
        sized = fit_both_sized(sums, owner, colour, level, meta.get("seed", 0), w_grid)
        for k, (wk, tk, ik) in sized.items():
            print(f"  {k} games: w_opp {wk}, temperature {tk:.3g}, held-out nll {ik['nll']} "
                  f"({ik['questions']} questions)")
    run = new_run_dir(args.runs, "rank",
                      f"{meta['method']}-{args.name}-{args.role}-s{meta['seed']}")
    write_run_meta(run, vars(args), state)
    ckpt = run / "final_model.pth"
    if sized or args.save_held_out:  # the held-out games
        keys = sorted(sums)
        np.savez_compressed(run / "held_out_sums.npz", row=np.array(keys),
                            player=np.array([owner[g] for g in keys]),
                            colour=np.array([str(colors[g]) for g in keys]),
                            level=np.array([level[owner[g]] for g in keys]),
                            own=np.stack([sums[g][0] for g in keys]),
                            opp=np.stack([sums[g][1] for g in keys]))
    extra = {"sized": {k: [wk, tk] for k, (wk, tk, ik) in sized.items() if ik["questions"]}}
    torch.save({"kind": "v1", "config": cfg, "state_dict": ck["state_dict"],
                "temperature": temperature, "w_opp": w, "source": str(src),
                **(extra if sized else {})}, ckpt)
    write_json(run / "summary.json", {
        "run_id": run.name, "task": "rank", "method": f"{meta['method']}-both", "role": args.role,
        "train_mask_sha256": meta["train_mask_sha256"], "seed": meta["seed"],
        "source_checkpoint": str(src), "source_sha256": sha256_file(src), "w_opp": w,
        "w_grid": list(w_grid),
        "temperature": temperature, "fit": info, "minutes": (time.time() - t0) / 60,
        "val_games": args.val_games or cfg["val_games"],
        "sized": {str(k): {"w_opp": wk, "temperature": tk, **ik}
                  for k, (wk, tk, ik) in sized.items()},
        "checkpoints": {ckpt.name: sha256_file(ckpt)}})
    print(f"w_opp {w}, temperature {temperature:.3g}, held-out nll {info['nll']}; run dir {run}")
    return 0


def _job_sums(args) -> tuple[np.ndarray, np.ndarray]:
    sgf, color = args
    return (style_windows_job((sgf, color, 0, ALL)),
            style_windows_job((sgf, opponent(color), 0, ALL)))


class BothSidesRank:
    """Bench predictor for v1 (``fit-both``) and v2 checkpoints: (own + w * opponent) / T."""

    task = "rank"

    def __init__(self, checkpoint: str, batch: int = 2048, processes: int = 8,
                 insurance: bool = False) -> None:
        self.checkpoint, self.batch, self.processes = checkpoint, batch, processes
        ck = torch.load(checkpoint, map_location="cpu")
        cfg = ck["config"]
        self.temperature, self.w_opp, self.kind = ck["temperature"], ck["w_opp"], ck["kind"]
        self.sized = {int(k): (float(v[0]), float(v[1])) for k, v in ck.get("sized", {}).items()}
        self.name = "rb-net2"
        # the opponent insurance (``aicup_go.rank.insurance``), references from the held-out
        # games saved next to a ``fit-both --sized`` checkpoint
        self.insurance = None
        self.decisions: dict[str, dict] = {}
        if insurance:
            held = Path(checkpoint).parent / "held_out_sums.npz"
            if not held.exists():
                raise SystemExit(f"insurance needs {held} (a fit-both --sized run)")
            self.insurance = calibrate(load_held(held))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.kind == "v1":
            self.model = LevelNet(cfg["channels"], cfg["blocks"])
        else:
            self.model = LevelNet2(cfg["channels"], cfg["blocks"], cfg["level_dim"],
                                   ck["players"], cfg["player_dim"])
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval().to(self.device)
        self.cache: dict[tuple[str, str], np.ndarray] = {}

    def params(self) -> dict[str, object]:
        out = {"checkpoint": self.checkpoint, "checkpoint_sha256": sha256_file(self.checkpoint),
               "kind": self.kind, "temperature": self.temperature, "w_opp": self.w_opp}
        if self.sized:
            out["sized"] = {str(k): list(v) for k, v in sorted(self.sized.items())}
        if self.insurance is not None:
            out["insurance"] = {k: ({str(a): b for a, b in v.items()} if isinstance(v, dict)
                                    else v) for k, v in self.insurance.items()}
        return out

    def weights(self, n: int) -> tuple[float, float]:
        """(w, T) for a question of ``n`` games."""
        return sized_params(self.sized, n) if self.sized else (self.w_opp, self.temperature)

    def _embed(self, jobs: list[tuple[str, str]]) -> None:
        todo = sorted({j for j in jobs if j not in self.cache})
        if self.processes <= 1:
            windows = map(_job_sums, todo)
            for job, (own, opp) in zip(todo, windows):
                self.cache[job] = self._sums(own, opp)
            return
        ctx = multiprocessing.get_context("forkserver")
        with ctx.Pool(self.processes) as pool:
            for job, (own, opp) in zip(todo, pool.imap(_job_sums, todo, chunksize=16)):
                self.cache[job] = self._sums(own, opp)

    def _sums(self, own: np.ndarray, opp: np.ndarray) -> np.ndarray:
        out = np.zeros((2, N_LEVELS))
        for i, w in enumerate((own, opp)):
            if len(w):
                out[i] = level_loglik(self.model, w, self.device, self.batch).sum(axis=0)
        return out

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], np.ndarray]]:
        out = {}
        for pool, qs in inp.questions.items():
            self._embed([(s, c) for q in qs for s, c in zip(q.sgfs, q.colors)])
            if self.insurance is not None:
                own = np.stack([sum(self.cache[(s, c)][0] for s, c in zip(q.sgfs, q.colors))
                                for q in qs])
                opp = np.stack([sum(self.cache[(s, c)][1] for s, c in zip(q.sgfs, q.colors))
                                for q in qs])
                sizes = np.array([len(q.sgfs) for q in qs])
                z, self.decisions[pool] = insured_logits(
                    own, opp, sizes, [q.colors[0] for q in qs],
                    [self.weights(len(q.sgfs)) for q in qs], self.insurance)
                print(f"insurance {pool}: {self.decisions[pool]}", flush=True)
            else:
                rows = []
                for q in qs:
                    w, t = self.weights(len(q.sgfs))
                    rows.append(sum(self.cache[(s, c)][0] + w * self.cache[(s, c)][1]
                                    for s, c in zip(q.sgfs, q.colors)) / t)
                z = np.stack(rows)
            z = z - z.max(axis=1, keepdims=True)
            p = np.exp(z)
            out[pool] = ([q.question_id for q in qs], p / p.sum(axis=1, keepdims=True))
        return out


def main(argv: Sequence[str] | None = None) -> int:
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("train", "fit-both"):
        print("usage: python -m aicup_go.rank.levelnet2 {train,fit-both} [options]")
        return 2
    return train(argv[1:]) if argv[0] == "train" else fit_v1_both(argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
