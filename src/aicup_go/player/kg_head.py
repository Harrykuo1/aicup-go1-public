"""K-head: a small identity head trained on KataGo Human SL's frozen per-move reading.

Per own move: the trunk's last map at the point played (``h``) and ``h`` minus its policy-weighted
expectation (``dev``), as in ``kg_lr``. Heads ``move`` (per-move MLP, attention pooling) and
``avg`` (``kg_lr``'s game features, MLP) give normalised game vectors, trained with
``style.exam_loss`` plus GE2E. Subcommands: ``extract``, ``more``, ``merge``, ``test-extract``
(readings), ``train``, ``cache`` (an upload's features file).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import time
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.common.repro import derive_seed, require_hash_seed, seed_everything
from aicup_go.common.runs import check_clean, new_run_dir, sha256_file, write_json, write_run_meta
from aicup_go.player.kg_lr import WIDTH, _init, own_positions

FEAT = 2 * WIDTH  # Human SL's h and dev
BUCKETS = 32
QUERY = 5
HUMAN = "humanv0"  # MoveReader's net: KataGo Human SL


def _net_kw(net: str) -> dict[str, str]:
    """``net=...`` for the reading helpers; nothing for Human SL."""
    return {} if net == HUMAN else {"net": net}


SUR_FLOOR = 0.05  # the weight of the most expected move


def sur_weights(pi: np.ndarray, floor: float = SUR_FLOOR) -> np.ndarray:
    """Each own move's weight max(``floor``, 1 - pi), pi Human SL's probability of the move
    played (float32)."""
    return np.clip(1.0 - np.asarray(pi, dtype=np.float32), floor, 1.0).astype(np.float32)


class MoveReader:
    """KataGo Human SL's per-move ``h`` and ``dev`` of games, in the order given.

    ``pi``: each game also yields its moves' probability of the move played under the
    policy of the same forward pass (float32; ``(index, x, plies, pi)``); ``x`` is computed as
    without it."""

    def __init__(self, profile: str = "rank_1k", maxply: int = 250, processes: int = 8,
                 batch: int = 256, flush: int = 4096, device: str = "cuda", net: str = HUMAN,
                 pi: bool = False) -> None:
        self.profile, self.maxply = profile, int(maxply)
        self.processes, self.batch, self.flush, self.device = processes, batch, flush, device
        self.net_name = net
        self.pi = bool(pi)
        self._net = None

    def net(self):
        if self._net is None:
            if self.net_name != HUMAN:
                raise SystemExit(f"network {self.net_name!r}: only {HUMAN} is supported")
            from aicup_go.katago.humannet import HumanNet
            self._net = HumanNet(device=self.device, deterministic=True)
        return self._net

    def width(self) -> int:
        """Channels of ``h`` (and of ``dev``): the net's trunk (Human SL 384, without loading it)."""
        return WIDTH if self.net_name == HUMAN else self.net().width

    def params(self) -> dict[str, object]:
        if self.net_name != HUMAN:
            raise SystemExit(f"network {self.net_name!r}: only {HUMAN} is supported")
        from aicup_go.katago.humannet import dict_checkpoint
        ck = dict_checkpoint()
        return {"katago": str(ck), "katago_sha256": sha256_file(ck), "profile": self.profile,
                "maxply": self.maxply, "batch": self.batch, "flush": self.flush}

    def _read(self, chunk: list[tuple[int, tuple]]) -> list[tuple]:
        from katago.train.model_pytorch import ExtraOutputs

        net = self.net()
        human = self.net_name == HUMAN
        bias = net.profile_bias((self.profile,))[0] if human else None
        bins = np.concatenate([r[0] for _, r in chunk])
        glob = np.concatenate([r[1] for _, r in chunk])
        tgt = np.concatenate([r[2] for _, r in chunk])
        rows, pas = [], []
        with torch.no_grad():
            for i in range(0, len(bins), self.batch):
                xb, xg = net.inputs(bins[i:i + self.batch], glob[i:i + self.batch])
                eo = ExtraOutputs(["trunkfinal"])
                if human:
                    pol = net.model(xb, xg, input_meta=bias.expand(len(xb), -1),
                                    extra_outputs=eo)[0][0][:, 0, :]
                else:  # no metadata input
                    pol = net.model(xb, xg, extra_outputs=eo)[0][0][:, 0, :]
                tf = eo.returned["trunkfinal"].flatten(2)
                t = torch.from_numpy(tgt[i:i + self.batch]).to(net.device)
                h = tf[torch.arange(len(t), device=net.device), :, t]
                occupied = (xb[:, 1] + xb[:, 2]).reshape(len(xb), -1) > 0
                pi = torch.softmax(pol[:, :361].masked_fill(occupied, float("-inf")), dim=1)
                expect = (tf * pi[:, None, :]).sum(dim=2)
                rows.append(torch.cat([h, h - expect], dim=1).float().cpu().numpy())
                if self.pi:  # the move played's probability, from this same pass
                    pas.append(pi[torch.arange(len(t), device=net.device), t].float().cpu().numpy())
        x = np.concatenate(rows)
        pa = np.concatenate(pas) if self.pi else None
        out, k = [], 0
        for gi, (_, _, tg, ply) in chunk:
            if pa is None:
                out.append((gi, x[k:k + len(tg)], ply))
            else:
                out.append((gi, x[k:k + len(tg)], ply, pa[k:k + len(tg)]))
            k += len(tg)
        return out

    def iter_games(self, jobs: Sequence[tuple]) -> Iterator[tuple]:
        """``(index, (moves, 768) float32, plies)`` for every game with an own move, in order
        (``pi``: ``(index, x, plies, (moves,) float32 probability of the move played)``).
        A job is ``(sgf, colour)`` or ``(sgf, colour, komi)`` (White's komi for that game)."""
        config = self.net().config
        args = [(j[0], j[1], self.maxply) + tuple(j[2:3]) for j in jobs]
        ctx = multiprocessing.get_context("forkserver")
        chunk: list[tuple[int, tuple]] = []
        npos = 0
        with ctx.Pool(self.processes, initializer=_init, initargs=(config,)) as pool:
            for gi, res in enumerate(pool.imap(own_positions, args, chunksize=8)):
                if res is not None:
                    chunk.append((gi, res))
                    npos += len(res[2])
                if npos >= self.flush:
                    yield from self._read(chunk)
                    chunk, npos = [], 0
        if chunk:
            yield from self._read(chunk)


def game_parts(x: np.ndarray, ply: np.ndarray, cuts: Sequence[int]) -> np.ndarray:
    """One game's per-move rows averaged inside each ply range ``[cuts[j], cuts[j + 1])``: all
    the ``h`` parts, then all the ``dev`` parts (zeros for an empty part). The width is the rows'
    half (Human SL 384)."""
    k = len(cuts) - 1
    w = x.shape[1] // 2
    out = np.zeros(2 * k * w)
    for j in range(k):
        sel = (ply >= cuts[j]) & (ply < cuts[j + 1])
        if sel.any():
            m = x[sel].astype(np.float64).mean(axis=0)
            out[j * w:(j + 1) * w] = m[:w]
            out[(k + j) * w:(k + j + 1) * w] = m[w:]
    return out


def game_average(x: np.ndarray, ply: np.ndarray, split: int = 60, top: int = 160) -> np.ndarray:
    """``kg_lr``'s 1,536 features from one game's per-move rows (zeros for an empty part)."""
    return game_parts(x, ply, (0, split, top))


# extra members read in the same pass (no head): kg-lr's parts again, and with a third part,
# ply 160 to 249
EXTRA_PARTS = {"kg-lr2": (0, 60, 160), "kg-lr3": (0, 60, 160, 250)}


class TemporalBlock(nn.Module):
    """One pre-norm self-attention layer over a game's own moves, written with plain matmuls and
    a masked softmax (no fused attention kernels, so training stays deterministic under
    ``use_deterministic_algorithms``), then a feed-forward layer."""

    def __init__(self, hidden: int, heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(hidden), nn.LayerNorm(hidden)
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.proj = nn.Linear(hidden, hidden)
        self.ff = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.GELU(),
                                nn.Linear(2 * hidden, hidden))
        self.drop = nn.Dropout(dropout)

    def forward(self, z: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        """``z`` (B, M, H); ``keep`` (B, M) the keys a move may attend to."""
        bsz, m, h = z.shape
        d = h // self.heads
        q, k, v = (t.reshape(bsz, m, self.heads, d).transpose(1, 2)
                   for t in self.qkv(self.n1(z)).chunk(3, dim=-1))
        s = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(d)
        s = s.masked_fill(~keep[:, None, None, :], -1e4)
        a = self.drop(torch.softmax(s, dim=-1))
        o = torch.matmul(a, v).transpose(1, 2).reshape(bsz, m, h)
        z = z + self.drop(self.proj(o))
        return z + self.drop(self.ff(self.n2(z)))


class MoveHead(nn.Module):
    def __init__(self, mu: torch.Tensor, sd: torch.Tensor, hidden: int = 256, dim: int = 128,
                 heads: int = 4, temporal: int = 0, tpos: bool = True, maxply: int = 250
                 ) -> None:
        """``temporal`` > 0: that many ``TemporalBlock`` layers between the per-move MLP and the
        pooling, so each move is read with the game's other own moves; ``tpos`` adds a learnt
        embedding of the exact ply first (without it the layers see the moves as a set, the
        order-free control). ``temporal`` 0: no such layers."""
        super().__init__()
        self.register_buffer("mu", mu.float())
        self.register_buffer("sd", sd.float())
        self.ply = nn.Embedding(BUCKETS, 32)
        # the moves' width from their mean (Human SL 768)
        self.mlp = nn.Sequential(nn.Linear(mu.shape[-1] + 32, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU())
        if temporal:
            self.blocks = nn.ModuleList(TemporalBlock(hidden) for _ in range(temporal))
            self.pos = nn.Embedding(maxply, hidden) if tpos else None
        else:
            self.blocks = None
        self.att = nn.Linear(hidden, heads)
        self.out = nn.Linear(hidden * (heads + 1), dim)

    def forward(self, x: torch.Tensor, ply: torch.Tensor, mask: torch.Tensor,
                weight: torch.Tensor | None = None) -> torch.Tensor:
        """``x`` (B, M, 768), ``ply`` (B, M), ``mask`` (B, M) true for a real move.

        ``weight`` (B, M) >= 0 (inference only): each move's weight; a move of weight 0 is left
        out like padding (also in the temporal layers), the attention adds log weight to its
        logits and the mean is the weighted mean. All ones gives the unweighted vector bit for
        bit; ``None``: no weights."""
        if weight is not None:
            weight = weight.float() * mask.float()
            mask = weight > 0
        b = torch.clamp(ply // 10, 0, BUCKETS - 1)
        z = self.mlp(torch.cat([(x.float() - self.mu) / self.sd, self.ply(b)], dim=-1))
        if self.blocks is not None:
            if self.pos is not None:
                z = z + self.pos(torch.clamp(ply, 0, self.pos.num_embeddings - 1))
            keep = mask.clone()
            keep[:, 0] |= ~mask.any(dim=1)  # a game without a move: one key, pooled away below
            for blk in self.blocks:
                z = blk(z, keep)
        if weight is not None:  # weighted pooling
            m = weight[..., None]
            a = self.att(z) + torch.log(weight.clamp(min=1e-12))[..., None]
            a = a.masked_fill(~mask[..., None], -1e4)
            w = torch.softmax(a, dim=1) * mask[..., None].float()
            pooled = (w[..., None] * z[:, :, None, :]).sum(1).flatten(1)
            mean = (z * m).sum(1) / m.sum(1).clamp(min=1e-12)
            return F.normalize(self.out(torch.cat([pooled, mean], dim=-1)), dim=-1)
        m = mask[..., None].float()
        a = self.att(z).masked_fill(~mask[..., None], -1e4)
        w = torch.softmax(a, dim=1) * m
        # elementwise, not einsum/bmm: torch routes some shapes to Triton, compiled on the spot
        pooled = (w[..., None] * z[:, :, None, :]).sum(1).flatten(1)
        mean = (z * m).sum(1) / m.sum(1).clamp(min=1)
        return F.normalize(self.out(torch.cat([pooled, mean], dim=-1)), dim=-1)


class AvgHead(nn.Module):
    def __init__(self, mu: torch.Tensor, sd: torch.Tensor, hidden: int = 512,
                 dim: int = 128) -> None:
        super().__init__()
        self.register_buffer("mu", mu.float())
        self.register_buffer("sd", sd.float())
        self.mlp = nn.Sequential(nn.Linear(mu.shape[-1], hidden), nn.GELU(),  # 4 x the trunk width
                                 nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.mlp((x.float() - self.mu) / self.sd), dim=-1)


def build_head(cfg: dict, mu: torch.Tensor, sd: torch.Tensor) -> nn.Module:
    if cfg["head"] == "move":
        return MoveHead(mu, sd, cfg["hidden"], cfg["dim"], temporal=cfg.get("temporal", 0),
                        tpos=cfg.get("tpos", True), maxply=cfg.get("maxply", 250))
    return AvgHead(mu, sd, cfg["hidden"], cfg["dim"])


# ----- extraction -----------------------------------------------------------------------------

def choose_players(corpus, mask: np.ndarray, games: int, players: int, val: int, seed: int,
                   extra: int = 0) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """``players`` training and ``val`` held-out players of the mask with at least ``games``
    games, each with ``games`` of them (rows sorted); deterministic given the seed. ``extra``
    more training players drawn after those, appended to the training list: the first
    ``players`` + ``val`` and their games are the same as with ``extra`` 0 (-1: every player
    left)."""
    by: dict[str, list[int]] = defaultdict(list)
    for r in np.flatnonzero(mask):
        by[corpus.player_id[r]].append(int(r))
    ok = sorted(p for p, rows in by.items() if len(rows) >= games)
    left = len(ok) - players - val
    if extra < 0:
        extra = max(left, 0)
    if extra > left:
        raise ValueError(f"kg-head: {extra} extra players asked, {left} left")
    rng = np.random.default_rng(derive_seed(seed, "kgh-players"))
    order = rng.permutation(len(ok))
    pick = [ok[i] for i in order[:players + val + extra]]
    groups = [np.sort(rng.choice(np.array(by[p]), games, replace=False)) for p in pick]
    return groups[:players] + groups[players + val:], groups[players:players + val]


def draw_more(rows_by_player: list[np.ndarray], used: list[np.ndarray], n: int, seed: int,
              label: str = "kgh-more") -> list[np.ndarray]:
    """For each player, up to ``n`` more of their games (corpus rows), none of the ``used`` ones,
    drawn without replacement and sorted; deterministic given the seed and the players' order (a
    player with fewer games left gets all that are left). ``label`` names the draw's stream (a
    second draw beyond a first one uses its own)."""
    rng = np.random.default_rng(derive_seed(seed, label))
    out = []
    for rows, u in zip(rows_by_player, used):
        left = np.setdiff1d(np.asarray(rows), np.asarray(u))
        k = min(n, len(left))
        out.append(np.sort(rng.choice(left, k, replace=False)) if k else left[:0])
    return out


def _read_games(rows: np.ndarray, corpus, maxply: int, processes: int, net: str = HUMAN
                ) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray, dict]:
    """KataGo's per-move reading of the given corpus rows, in that order (extract's arrays)."""
    return _read_jobs([(corpus.sgf[r], corpus.color[r]) for r in rows], maxply, processes,
                      **_net_kw(net))


def _read_jobs(jobs: list[tuple[str, str]], maxply: int, processes: int, net: str = HUMAN
               ) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray, dict]:
    """KataGo's per-move reading of ``(sgf, colour)`` jobs, in that order (extract's arrays);
    ``net`` as ``MoveReader``'s."""
    reader = MoveReader(maxply=maxply, processes=processes, net=net)
    t0 = time.time()
    xs, plies = [], []
    counts = np.zeros(len(jobs), np.int64)
    avg = np.zeros((len(jobs), 4 * reader.width()))
    for gi, x, ply in reader.iter_games(jobs):
        xs.append(x.astype(np.float16))
        plies.append(ply.astype(np.int16))
        counts[gi] = len(ply)
        avg[gi] = game_average(x, ply)
        if gi % 2000 == 0:
            print(f"{gi}/{len(jobs)} games, {time.time() - t0:.0f} s", flush=True)
    return xs, plies, counts, avg, {**reader.params(), "seconds": round(time.time() - t0)}


def more(argv: Sequence[str] | None = None) -> int:
    """``more``: for the training players of a K-head moves dir (``--base``; its players drawn
    again with the same role, seed and games, checked against its mask), up to ``--more`` more
    games each, none of the dir's own (``draw_more``); validation players get none. Saved in
    extract's layout, ``group`` = the player's index in the base dir; ``train --more-moves``
    reads it beside the base."""
    from aicup_go.bench.roles import load_role, mask_fingerprint

    ap = argparse.ArgumentParser(prog="python -m aicup_go.player.kg_head more")
    ap.add_argument("--base", required=True)
    ap.add_argument("--more", type=int, required=True)
    ap.add_argument("--after", default="",
                    help="a more dir of the same base (no --after of its own): its games "
                         "are drawn again and kept out, so this dir adds up to --more beyond "
                         "them (the draw's stream kgh-more2)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/bench/v1.toml")
    ap.add_argument("--data", default="data/raw/v1.0/training")
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args(argv)
    require_hash_seed()
    state = check_clean(a.allow_dirty)
    mb = json.loads((Path(a.base) / "meta.json").read_text(encoding="utf-8"))
    seed_everything(mb["seed"], deterministic=True)
    torch.backends.cudnn.benchmark = False
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    _, corpus, mask = load_role(a.config, a.data, mb["role"])
    if mask_fingerprint(mask) != mb["mask_sha256"]:
        raise SystemExit("more: the role's mask is not the base dir's")
    merged = mb.get("merged")
    base_players = merged["base_players"] if merged else mb["players"]
    train, val = choose_players(corpus, mask, mb["games"], base_players, mb["val"], mb["seed"],
                                -1 if merged else 0)
    if (len(train), len(val)) != (mb["players"], mb["val"]):
        raise SystemExit(f"more: drew {len(train)}+{len(val)} players, the base has "
                         f"{mb['players']}+{mb['val']}")
    group0 = np.load(Path(a.base) / "group.npy")
    if [len(g) for g in train + val] != list(np.bincount(group0, minlength=len(train) + len(val))):
        raise SystemExit("more: the base's games a player differ from the draw")
    # the draw is the base's own games: their own-move counts (no network) against the base's
    from aicup_go.common.moves import PASS, game_points
    maxply = mb["reader"]["maxply"]
    net = mb["reader"].get("net", HUMAN)  # the base's network
    if MoveReader(maxply=maxply, processes=a.processes, net=net).params() != mb["reader"]:
        raise SystemExit("more: the reader's settings are not the base's")
    stored = np.diff(np.load(Path(a.base) / "offsets.npy"))
    rows0 = np.concatenate(train + val)
    k = min(1000, len(rows0))
    fast = np.zeros(k, np.int64)
    for i, r in enumerate(rows0[:k]):
        c, pt = game_points(corpus.sgf[r])
        t = min(len(pt), maxply)
        fast[i] = int(((c[:t] == (corpus.color[r] == "W")) & (pt[:t] != PASS)).sum())
    if (fast < stored[:k]).any() or (fast == stored[:k]).mean() < 0.995:
        raise SystemExit("more: the drawn games' own moves do not match the base's")
    by: dict[str, list[int]] = defaultdict(list)
    for r in np.flatnonzero(mask):
        by[corpus.player_id[r]].append(int(r))
    rows_by = [np.array(by[corpus.player_id[g[0]]]) for g in train]
    after = None
    if a.after:
        after = Path(a.after)
        ma = json.loads((after / "meta.json").read_text(encoding="utf-8"))
        if Path(ma["base"]).resolve() != Path(a.base).resolve() or ma.get("after") \
                or ma["players"] != len(train):
            raise SystemExit(f"more: --after {after} is not a first more dir of {a.base}")
        prev = draw_more(rows_by, train, ma["more"], mb["seed"])
        if [len(p) for p in prev] != list(np.bincount(np.load(after / "group.npy"),
                                                        minlength=len(train))):
            raise SystemExit(f"more: the draw of --after {after} is not its games a player")
        used = [np.union1d(t, p) for t, p in zip(train, prev)]
        picks = draw_more(rows_by, used, a.more, mb["seed"], label="kgh-more2")
    else:
        picks = draw_more(rows_by, train, a.more, mb["seed"])
    rows = np.concatenate(picks)
    group = np.repeat(np.arange(len(train)), [len(p) for p in picks])
    xs, plies, counts, avg, reader = _read_games(rows, corpus, mb["reader"]["maxply"],
                                                 a.processes, **_net_kw(net))
    del corpus
    offsets = np.zeros(len(rows) + 1, np.int64)
    offsets[1:] = np.cumsum(counts)
    np.save(out / "moves.npy", np.concatenate(xs))
    np.save(out / "ply.npy", np.concatenate(plies))
    np.save(out / "offsets.npy", offsets)
    np.save(out / "avg.npy", avg.astype(np.float32))
    np.save(out / "group.npy", group)
    meta = {"role": mb["role"], "mask_sha256": mb["mask_sha256"], "players": len(train),
            "val": 0, "more": a.more, "base": str(a.base), "seed": mb["seed"],
            "games_drawn": len(rows),
            "players_short": int(sum(len(p) < a.more for p in picks)),
            "moves": int(offsets[-1]), "seconds": reader.pop("seconds"), "reader": reader,
            "base_check": {"games": k, "own-move counts equal": float((fast == stored[:k]).mean())},
            "state": state}
    if after is not None:
        meta["after"] = str(after)
    write_json(out / "meta.json", meta)
    print(json.dumps({k: v for k, v in meta.items() if k != "state"}), flush=True)
    return 0


def test_extract(argv: Sequence[str] | None = None) -> int:
    """``test-extract``: KataGo's per-move reading of a test set's candidate games (each pool's
    candidates file: ``game_id, player_id, sgf_content, color``), in extract's layout with every
    candidate a training player (``val`` 0, ``source`` "aicup-test"). Candidates are numbered pool
    by pool in the order given, each pool's in sorted id order, their games in sorted game id
    order. ``train --ext-moves`` adds them as extra identities. ``--questions``: the pools'
    question files instead, every question a group of its games (source "aicup-test-questions":
    unlabelled games for ``train``, never an identity)."""
    import csv

    ap = argparse.ArgumentParser(prog="python -m aicup_go.player.kg_head test-extract")
    ap.add_argument("--candidates", default="",
                    help="comma-separated candidates CSVs, one per pool (public first)")
    ap.add_argument("--questions", default="",
                    help="comma-separated question CSVs instead (question_id, num_games, sgf_i, "
                         "color_i; one per pool, public first): every question a group of its games in the "
                         "order given (source aicup-test-questions); the question ids are only the grouping")
    ap.add_argument("--out", required=True)
    ap.add_argument("--maxply", type=int, default=250)
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--net", default=HUMAN,
                    help="the KataGo network (default humanv0, Human SL)")
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args(argv)
    if bool(a.candidates) == bool(a.questions):
        raise SystemExit("give one of --candidates and --questions")
    require_hash_seed()
    state = check_clean(a.allow_dirty)
    seed_everything(0, deterministic=True)
    torch.backends.cudnn.benchmark = False
    csv.field_size_limit(1 << 30)
    files = [Path(f) for f in (a.candidates or a.questions).split(",")]
    jobs, group, pools = [], [], []
    for f in files:
        by: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        with open(f, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if a.questions:  # a question's games sgf_1..sgf_n, keyed by their place (sorts as given)
                    n = int(r["num_games"])
                    for i in range(1, n + 1):
                        if r[f"color_{i}"] not in ("B", "W") or not r[f"sgf_{i}"]:
                            raise SystemExit(f"{f}: {r['question_id']} game {i}")
                        by[r["question_id"]].append((f"{i:03d}", r[f"sgf_{i}"], r[f"color_{i}"]))
                    continue
                if r["color"] not in ("B", "W"):
                    raise SystemExit(f"{f}: colour {r['color']!r}")
                by[r["player_id"]].append((r["game_id"], r["sgf_content"], r["color"]))
        first = sum(p["candidates"] for p in pools)
        for i, pid in enumerate(sorted(by)):
            for _, sgf, color in sorted(by[pid]):
                jobs.append((sgf, color))
                group.append(first + i)
        pools.append({"file": str(f), "sha256": sha256_file(f), "candidates": len(by),
                      "games": sum(len(v) for v in by.values())})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    xs, plies, counts, avg, reader = _read_jobs(jobs, a.maxply, a.processes, **_net_kw(a.net))
    offsets = np.zeros(len(jobs) + 1, np.int64)
    offsets[1:] = np.cumsum(counts)
    np.save(out / "moves.npy", np.concatenate(xs))
    np.save(out / "ply.npy", np.concatenate(plies))
    np.save(out / "offsets.npy", offsets)
    np.save(out / "avg.npy", avg.astype(np.float32))
    np.save(out / "group.npy", np.asarray(group, np.int64))
    meta = {"source": "aicup-test-questions" if a.questions else "aicup-test", "pools": pools,
            "players": int(group[-1]) + 1, "val": 0,
            "games": len(jobs), "games_without_own_move": int((counts == 0).sum()),
            "moves": int(offsets[-1]), "seconds": reader.pop("seconds"), "reader": reader,
            "state": state}
    write_json(out / "meta.json", meta)
    print(json.dumps({k: v for k, v in meta.items() if k != "state"}), flush=True)
    return 0


def extract(argv: Sequence[str] | None = None) -> int:
    from aicup_go.bench.roles import load_role, mask_fingerprint

    ap = argparse.ArgumentParser(description="KataGo per-move reading of role players' games")
    ap.add_argument("--role", default="M_A")
    ap.add_argument("--config", default="configs/bench/v1.toml")
    ap.add_argument("--data", default="data/raw/v1.0/training")
    ap.add_argument("--out", required=True)
    ap.add_argument("--players", type=int, default=3000)
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--games", type=int, default=16)
    ap.add_argument("--maxply", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--extra", type=int, default=0,
                    help="more training players after --players + --val (-1: all left)")
    ap.add_argument("--only-extra", action="store_true",
                    help="read only the --extra players (for merge with the dir of --players)")
    ap.add_argument("--net", default=HUMAN,
                    help="the KataGo network (default humanv0, Human SL)")
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args(argv)
    require_hash_seed()
    state = check_clean(a.allow_dirty)
    seed_everything(a.seed, deterministic=True)
    torch.backends.cudnn.benchmark = False
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    _, corpus, mask = load_role(a.config, a.data, a.role)
    train, val = choose_players(corpus, mask, a.games, a.players, a.val, a.seed, a.extra)
    extra = len(train) - a.players
    if a.only_extra:
        train, val = train[a.players:], []
    rows = np.concatenate(train + val)
    group = np.repeat(np.arange(len(train) + len(val)), [len(g) for g in train + val])
    jobs = [(corpus.sgf[r], corpus.color[r]) for r in rows]
    mask_sha = mask_fingerprint(mask)
    del corpus
    reader = MoveReader(maxply=a.maxply, processes=a.processes, net=a.net)
    t0 = time.time()
    xs, plies, offsets, avg = [], [], np.zeros(len(jobs) + 1, np.int64), np.zeros((len(jobs),
                                                                                    4 * reader.width()))
    counts = np.zeros(len(jobs), np.int64)
    for gi, x, ply in reader.iter_games(jobs):
        xs.append(x.astype(np.float16))
        plies.append(ply.astype(np.int16))
        counts[gi] = len(ply)
        avg[gi] = game_average(x, ply)
        if gi % 2000 == 0:
            print(f"{gi}/{len(jobs)} games, {time.time() - t0:.0f} s", flush=True)
    # iter_games yields in game order; games with no own move have no rows
    offsets[1:] = np.cumsum(counts)
    np.save(out / "moves.npy", np.concatenate(xs))
    np.save(out / "ply.npy", np.concatenate(plies))
    np.save(out / "offsets.npy", offsets)
    np.save(out / "avg.npy", avg.astype(np.float32))
    np.save(out / "group.npy", group)
    meta = {"role": a.role, "mask_sha256": mask_sha, "players": len(train), "val": len(val),
            "games": a.games, "seed": a.seed, "moves": int(offsets[-1]),
            "seconds": round(time.time() - t0), "reader": reader.params(), "state": state}
    if a.extra:
        meta.update({"extra": extra, "only_extra": a.only_extra, "base_players": a.players,
                     "base_val": a.val})
    write_json(out / "meta.json", meta)
    print(json.dumps({k: v for k, v in meta.items() if k != "state"}), flush=True)
    return 0


def merge(argv: Sequence[str] | None = None) -> int:
    """``merge``: a ``--players`` dir (``--base``) and the ``--only-extra`` dir drawn after
    it (``--extra``, same role, seed, games and reader) into one dir: the base's training players,
    then the extra players (training), then the base's validation players. Training on it with
    ``--max-players`` = the base's players gives the base's head bit for bit."""
    ap = argparse.ArgumentParser(prog="python -m aicup_go.player.kg_head merge")
    ap.add_argument("--base", required=True)
    ap.add_argument("--extra", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    b, e = Path(a.base), Path(a.extra)
    mb = json.loads((b / "meta.json").read_text(encoding="utf-8"))
    me = json.loads((e / "meta.json").read_text(encoding="utf-8"))
    same = ("role", "mask_sha256", "games", "seed", "reader")
    if not me.get("only_extra") or any(mb[k] != me[k] for k in same) \
            or (me["base_players"], me["base_val"]) != (mb["players"], mb["val"]):
        raise SystemExit(f"merge: {e} is not the extra players drawn after {b}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    ob, oe = np.load(b / "offsets.npy"), np.load(e / "offsets.npy")
    gb, ge = np.load(b / "group.npy"), np.load(e / "group.npy")
    nb, ne = mb["players"], me["players"]
    split = int(np.flatnonzero(gb >= nb)[0]) if (gb >= nb).any() else len(gb)  # first val game
    if not (gb[:split] < nb).all() or not (gb[split:] >= nb).all():
        raise SystemExit("merge: the base's games are not training then validation")
    mv = int(ob[split])  # first validation move
    for name in ("moves", "ply"):
        xb = np.load(b / f"{name}.npy", mmap_mode="r")
        xe = np.load(e / f"{name}.npy", mmap_mode="r")
        o = np.lib.format.open_memmap(out / f"{name}.npy", mode="w+", dtype=xb.dtype,
                                      shape=(len(xb) + len(xe), *xb.shape[1:]))
        o[:mv] = xb[:mv]
        o[mv:mv + len(xe)] = xe
        o[mv + len(xe):] = xb[mv:]
        o.flush()
        del o
    ab, ae = np.load(b / "avg.npy"), np.load(e / "avg.npy")
    np.save(out / "avg.npy", np.concatenate([ab[:split], ae, ab[split:]]))
    counts = np.concatenate([np.diff(ob)[:split], np.diff(oe), np.diff(ob)[split:]])
    np.save(out / "offsets.npy", np.concatenate([[0], np.cumsum(counts)]).astype(ob.dtype))
    np.save(out / "group.npy", np.concatenate([gb[:split], ge + nb, gb[split:] + ne]))
    meta = {**mb, "players": nb + ne, "moves": int(mb["moves"]) + int(me["moves"]),
            "merged": {"base": str(b), "extra": str(e), "base_players": nb, "extra_players": ne,
                       "base_state": mb["state"], "extra_state": me["state"]}}
    write_json(out / "meta.json", meta)
    print(json.dumps({"players": nb + ne, "val": mb["val"], "moves": meta["moves"]}), flush=True)
    return 0


# ----- training -------------------------------------------------------------------------------

def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Adjacent ``(lo, hi)`` row ranges joined (in order), so the sums run over the same chunks
    as one range would."""
    out: list[list[int]] = []
    for lo, hi in spans:
        if out and out[-1][1] == lo:
            out[-1][1] = hi
        elif hi > lo:
            out.append([lo, hi])
    return [(lo, hi) for lo, hi in out]


def shuffle_owners(games: list[np.ndarray], stratum: np.ndarray, seed: int) -> list[np.ndarray]:
    """A control: single games handed to other owners (not whole players renumbered).
    ``games[j]`` are owner j's game indices, ``stratum[j]`` per game of ``np.concatenate(games)``
    (e.g. pool and colour); within each stratum the games are dealt out again at random, each
    owner keeping how many games of each stratum it had."""
    owner = np.concatenate([np.full(len(g), j) for j, g in enumerate(games)])
    gid = np.concatenate(games)
    if len(stratum) != len(gid):
        raise ValueError("one stratum a game")
    rng = np.random.default_rng(seed)
    new = gid.copy()
    for s in np.unique(stratum):
        at = np.flatnonzero(stratum == s)
        new[at] = gid[at][rng.permutation(len(at))]
    return [np.sort(new[owner == j]) for j in range(len(games))]


def split_places(name: str, n: int, games: int = 10) -> np.ndarray:
    """``(n, k)`` places (game id order) of each candidate's held-out games in split ``name`` of a
    leave-games-out check on the test candidates (``n`` the pool's candidates in its order):
    ``k1f<f>`` every candidate's game f; ``k<k>s<s>`` the first k of one permutation of the
    ``games`` places a candidate, ``default_rng(1000 k + s)``."""
    import re

    m = re.fullmatch(r"k(\d+)([fs])(\d+)", name)
    if not m:
        raise SystemExit(f"--ext-holdout-split {name!r}: k1f<f> or k<k>s<s>")
    k, kind, v = int(m[1]), m[2], int(m[3])
    if kind == "f":
        if k != 1 or not 0 <= v < games:
            raise SystemExit(f"--ext-holdout-split {name}: folds are k1f0..k1f{games - 1}")
        return np.full((n, 1), v, dtype=np.int64)
    if not 1 < k < games:
        raise SystemExit(f"--ext-holdout-split {name}: k in 2..{games - 1}")
    rng = np.random.default_rng(1000 * k + v)
    return np.stack([rng.permutation(games) for _ in range(n)])[:, :k].astype(np.int64)


class Moves:
    """The extracted moves on the device; batches of padded games."""

    def __init__(self, d: Path, device: torch.device, cap: int, host: bool = False,
                 more: Path | None = None, take: int = 0, seed: int = 0,
                 ext: Path | None = None, ext_shuffle: bool = False, ext_pool: int = -1,
                 ext_holdout: int = -1, ext_holdout_split: str = "", unlab: Path | None = None,
                 ext_extra: Path | None = None) -> None:
        """``host``: keep the moves in host memory and send each batch to the device (more games
        than the device holds); the batches are the same values either way. ``more``: a
        ``kg_head more`` dir of this dir, its games appended (each training player's list gets
        them); ``take`` > 0 keeps a seeded random ``take`` of each player's. ``ext``: a
        ``test-extract`` dir (the official candidates, all training, read with the same
        reader): its players are appended to the training list
        (after the validation players' indices) and their games are left out of ``stats``, so
        the moves' spread stays the competition players'. Without ``more`` and ``ext``, only this
        dir's arrays are loaded. ``ext_holdout_split``: each identity's games at its places in
        that split (``split_places``, drawn for its index within its pool) left out, e.g.
        ``k2s0`` two games a candidate; empty (the default): nothing left out."""
        self.meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        store = torch.device("cpu") if host else device
        ob, gb = np.load(d / "offsets.npy"), np.load(d / "group.npy")
        self.n_base = len(gb)
        dirs, offs, groups = [d], [ob], [gb]
        mores = [] if more is None else list(more) if isinstance(more, (list, tuple)) else [more]
        if len(mores) > 1 and take:
            raise SystemExit("--more-take goes with one more dir only")
        info = []
        for i, md in enumerate(mores):  # a second dir drawn beyond the first (more --after)
            mm = json.loads((md / "meta.json").read_text(encoding="utf-8"))
            if Path(mm["base"]).resolve() != d.resolve() or mm["players"] != self.meta["players"] \
                    or any(mm[k] != self.meta[k] for k in ("role", "mask_sha256", "reader")):
                raise SystemExit(f"--more-moves: {md} is not a more dir of {d}")
            if (Path(mm["after"]).resolve() if mm.get("after") else None) != (
                    mores[i - 1].resolve() if i else None):
                raise SystemExit(f"--more-moves: {md} is not drawn after the dir before it")
            gm = np.load(md / "group.npy").copy()
            if take:
                rng = np.random.default_rng(derive_seed(seed, "kgh-take"))
                for p in range(mm["players"]):
                    g = np.flatnonzero(gm == p)
                    if len(g) > take:
                        gm[np.setdiff1d(g, rng.choice(g, take, replace=False))] = -1
            dirs.append(md)
            offs.append(np.load(md / "offsets.npy"))
            groups.append(gm)
            info.append({"dir": str(md), "take": take, "games": int((gm >= 0).sum())})
        if info:
            self.meta = {**self.meta, "more": info[0] if len(info) == 1 else info}
        self.n_comp = sum(len(g) for g in groups)  # the competition players' games
        n0 = self.meta["players"] + self.meta["val"]
        n_ext = 0
        if ext is not None:
            me = json.loads((ext / "meta.json").read_text(encoding="utf-8"))
            ge = np.load(ext / "group.npy")
            if me.get("source") != "aicup-test" or me.get("val") != 0 \
                    or me["reader"] != self.meta["reader"]:
                raise SystemExit(f"--ext-moves: {ext} is not a test-extract dir "
                                 "with this reader")
            if len(ge) and ((np.diff(ge) < 0).any() or ge[0] < 0
                            or ge[-1] != me["players"] - 1):
                raise SystemExit(f"--ext-moves: {ext}'s players are not 0..N-1 in order")
            n_ext = me["players"]
            dirs.append(ext)
            offs.append(np.load(ext / "offsets.npy"))
            groups.append(ge + n0)
            self.meta = {**self.meta, "ext": {"dir": str(ext), "players": n_ext,
                                              "games": len(ge)}}
        self.unlab = np.zeros(0, np.int64)
        self.ext_held = np.zeros(0, np.int64)
        self.extra_games: dict[int, list[np.ndarray]] = {}  # identity -> its --ext-extra games
        if unlab is not None:  # a test-extract --questions dir (a question = one group of games),
            # never a training identity: unlabelled games for --ent-weight
            if ext is None:
                raise SystemExit("--unlab-moves needs --ext-moves")
            mu_ = json.loads((unlab / "meta.json").read_text(encoding="utf-8"))
            gu = np.load(unlab / "group.npy")
            if mu_.get("source") != "aicup-test-questions" or mu_["reader"] != self.meta["reader"]:
                raise SystemExit(f"--unlab-moves: {unlab} is not a test-extract --questions dir with this reader")
            if len(gu) and ((np.diff(gu) < 0).any() or gu[0] < 0):
                raise SystemExit(f"--unlab-moves: {unlab}'s questions are not in order")
            u_first = sum(len(o) - 1 for o in offs)  # the unlabelled games' first global index
            dirs.append(unlab)
            offs.append(np.load(unlab / "offsets.npy"))
            groups.append(gu + n0 + n_ext + 1)  # beyond every identity, so the ext cuts below stay right
            qsizes = [p_["candidates"] for p_ in mu_.get("pools", [])]
            qpool = np.repeat(np.arange(len(qsizes)), qsizes)[gu] if qsizes else np.zeros(len(gu), np.int64)
            keep_u = np.ones(len(gu), bool) if ext_pool < 0 else qpool == ext_pool
            self.unlab = u_first + np.flatnonzero(keep_u)
            self.unlab_group = (u_first, gu, np.cumsum([0] + qsizes))  # for --ext-extra
            self.meta = {**self.meta, "unlab": {"dir": str(unlab), "games": int(keep_u.sum()), "pool": ext_pool}}
        if len(dirs) == 1:
            self.off, self.group = ob, gb
            x, ply, avg = (np.load(d / f"{k}.npy") for k in ("moves", "ply", "avg"))
        else:
            shifts = np.cumsum([0] + [int(o[-1]) for o in offs])
            self.off = np.concatenate([o[:-1] + s for o, s in zip(offs, shifts)]
                                      + [shifts[-1:]]).astype(np.int64)
            self.group = np.concatenate(groups)
            parts = []
            for k in ("moves", "ply"):
                xs = [np.load(p / f"{k}.npy", mmap_mode="r") for p in dirs]
                full = np.empty((sum(len(v) for v in xs), *xs[0].shape[1:]), xs[0].dtype)
                at = 0
                for v in xs:
                    full[at:at + len(v)] = v
                    at += len(v)
                parts.append(full)
            x, ply = parts
            avg = np.concatenate([np.load(p / "avg.npy") for p in dirs])
        self.x = torch.from_numpy(x).to(store)
        self.ply = torch.from_numpy(ply.astype(np.int64)).to(store)
        self.avg = torch.from_numpy(avg).to(device)
        self.device, self.cap, self.store = device, cap, store
        self.crop: tuple[int, int] | None = None  # own moves a training game, drawn (random crops)
        n = self.meta["players"]
        self.games = [np.flatnonzero(self.group[:self.n_comp] == p) for p in range(n0)]
        self.train, self.val = list(range(n)), list(range(n, n0))
        if n_ext:
            cuts = self.n_comp + np.searchsorted(self.group[self.n_comp:],
                                                 np.arange(n0, n0 + n_ext + 1))
            eg = [np.arange(cuts[j], cuts[j + 1]) for j in range(n_ext)]
            sizes = [p.get("candidates", p.get("players")) for p in me.get("pools", [])]
            pooled = bool(sizes) and sum(sizes) == n_ext
            if not pooled:
                sizes = [n_ext]
            pool = np.repeat(np.arange(len(sizes)), sizes)
            if ext_holdout_split:  # each identity's index within its pool (the dir's order)
                in_pool = np.concatenate([np.arange(s) for s in sizes])
            if ext_pool >= 0:  # only this pool's identities
                if len(sizes) < 2 or ext_pool >= len(sizes):
                    raise SystemExit(f"--ext-pool: {ext} has pools 0..{len(sizes) - 1}")
                keep = np.flatnonzero(pool == ext_pool)
                eg, pool = [eg[j] for j in keep], pool[keep]
                if ext_holdout_split:
                    in_pool = in_pool[keep]
                self.meta = {**self.meta, "ext": {**self.meta["ext"], "pool": ext_pool,
                                                  "players kept": len(eg)}}
            if ext_holdout >= 0 and ext_holdout_split:
                raise SystemExit("--ext-holdout and --ext-holdout-split: give one of them")
            if ext_holdout >= 0:  # each identity's game at this place (the dir's order) left out
                # of training, so a leave-one-out check reads it untrained
                if min(len(g) for g in eg) <= ext_holdout:
                    raise SystemExit(f"--ext-holdout {ext_holdout}: an identity has fewer games")
                self.ext_held = np.asarray([g[ext_holdout] for g in eg], np.int64)  # --unlab-held
                eg = [np.delete(g, ext_holdout) for g in eg]
                self.meta = {**self.meta, "ext": {**self.meta["ext"], "holdout": ext_holdout}}
            if ext_holdout_split:  # the identity's games at its places in that split left out,
                # so the split reads them untrained
                if not pooled or me.get("source") != "aicup-test":
                    raise SystemExit("--ext-holdout-split needs a test-extract dir (pools of candidates)")
                if any(len(g) != 10 for g in eg):
                    raise SystemExit("--ext-holdout-split: every candidate needs 10 games")
                places = {p: split_places(ext_holdout_split, s) for p, s in enumerate(sizes)}
                at = np.stack([places[int(p)][int(i)] for p, i in zip(pool, in_pool)])
                eg = [np.delete(g, x) for g, x in zip(eg, at)]
                self.meta = {**self.meta, "ext": {
                    **self.meta["ext"], "holdout split": ext_holdout_split, "holdout games": int(at.shape[1]),
                    "holdout places sha256": hashlib.sha256(np.ascontiguousarray(at).tobytes()).hexdigest()}}
            if ext_shuffle:  # control: the same games, each dealt to another owner
                gid = np.concatenate(eg)
                colour = ply[self.off[gid]] % 2  # own moves' plies: even black, odd white
                eg = shuffle_owners(eg, np.repeat(pool, [len(g) for g in eg]) * 2 + colour,
                                    derive_seed(seed, "kgh-ext-shuffle"))
                self.meta = {**self.meta, "ext": {**self.meta["ext"], "shuffle": "pool,colour"}}
            if ext_extra is not None:  # pseudo-labelled questions' games appended to identities
                if unlab is None or ext_pool < 0:
                    raise SystemExit("--ext-extra needs --unlab-moves and --ext-pool")
                u_first, gu, qcut = self.unlab_group
                rows = json.loads(Path(ext_extra).read_text(encoding="utf-8"))
                n_add = 0
                for r in rows:
                    if int(r["pool"]) != ext_pool:
                        continue
                    ci, qi = int(r["candidate index"]), int(r["question index"])
                    if not (0 <= ci < len(eg) and 0 <= qi < qcut[ext_pool + 1] - qcut[ext_pool]):
                        raise SystemExit(f"--ext-extra: index out of range in {r}")
                    add = u_first + np.flatnonzero(gu == qcut[ext_pool] + qi)
                    self.extra_games.setdefault(n0 + ci, []).append(add)  # for --ext-extra-from
                    eg[ci] = np.concatenate([eg[ci], add])  # after the held-out place was dropped
                    n_add += len(add)
                self.meta = {**self.meta, "ext": {**self.meta["ext"], "extra": str(ext_extra), "extra games": n_add}}
            self.games += eg
            self.train += list(range(n0, n0 + len(eg)))
        elif ext_shuffle or ext_pool >= 0 or ext_holdout >= 0 or ext_holdout_split:
            raise SystemExit("--ext-shuffle, --ext-pool, --ext-holdout and --ext-holdout-split "
                             "need --ext-moves")

    def stats(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mean and spread of the training players' moves and game features."""
        # the base dir keeps its training games first, then the validation players'
        last = min(int(self.games[p][0]) for p in self.val) if self.val else self.n_base
        spans = [(0, int(self.off[last]))]
        games = [np.arange(last)]
        if self.n_base < self.n_comp:  # the appended more games (kept ones); not the ext games
            kept = np.flatnonzero(self.group[self.n_base:self.n_comp] >= 0) + self.n_base
            spans += [(int(self.off[g]), int(self.off[g + 1])) for g in kept]
            games.append(kept)
        s = torch.zeros(self.x.shape[1], dtype=torch.float64, device=self.device)  # any width
        s2 = torch.zeros_like(s)
        tr = 0
        for lo, hi in _merge_spans(spans):
            for i in range(lo, hi, 1 << 19):
                x = self.x[i:min(hi, i + (1 << 19))].to(self.device).double()
                s += x.sum(0)
                s2 += (x * x).sum(0)
            tr += hi - lo
        mu = s / tr
        sd = (s2 / tr - mu * mu).clamp(min=0).sqrt() + 1e-6
        a = self.avg[torch.from_numpy(np.concatenate(games)).to(self.device)].double()
        return mu, sd, a.mean(0), a.std(0) + 1e-6

    def padded(self, gids: np.ndarray, rng: np.random.Generator | None
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Games' moves padded to the longest (at most ``cap`` moves, drawn at random in
        training when longer; the first ``cap`` otherwise)."""
        idx, lens = [], []
        for g in gids:
            lo, hi = int(self.off[g]), int(self.off[g + 1])
            r = np.arange(lo, hi)
            if rng is not None and self.crop is not None:  # a random subset of k moves
                k = int(rng.integers(self.crop[0], self.crop[1] + 1))
                if len(r) > k:
                    r = np.sort(rng.choice(r, k, replace=False))
            if len(r) > self.cap:
                r = np.sort(rng.choice(r, self.cap, replace=False)) if rng is not None \
                    else r[:self.cap]
            idx.append(r)
            lens.append(len(r))
        m = max(max(lens), 1)
        full = np.zeros((len(gids), m), np.int64)
        mask = np.zeros((len(gids), m), bool)
        for i, r in enumerate(idx):
            full[i, :len(r)] = r
            mask[i, :len(r)] = True
        t = torch.from_numpy(full).to(self.store)
        mk = torch.from_numpy(mask).to(self.device)
        return self.x[t].to(self.device), self.ply[t].to(self.device), mk

    def batch(self, players: list[int], per: int, rng: np.random.Generator) -> np.ndarray:
        out = []
        for p in players:
            g = self.games[p]
            if len(g) >= per:
                out.append(rng.choice(g, per, replace=False))
            else:  # --ext-short: an identity with fewer games; its last QUERY drawn are
                # the query games, the others the references, repeated to fill the slots
                d = rng.permutation(g)
                out.append(np.concatenate([np.resize(d[:-QUERY], per - QUERY), d[-QUERY:]]))
        return np.concatenate(out)


def same_level_draw(rng: np.random.Generator, train: Sequence[int], level: np.ndarray,
                    players: int) -> list[int]:
    """A step's ``players`` training players of one level (the level drawn in proportion to its
    training players), filled from the nearest levels (the lower one first on a tie) when the
    level has too few. ``level[p]`` is player ``p``'s level (``--level-file``)."""
    train = np.asarray(train)
    lv = np.asarray(level)[train]
    levels, counts = np.unique(lv, return_counts=True)
    first = int(rng.choice(levels, p=counts / counts.sum()))
    chosen: list[int] = []
    for x in sorted(levels.tolist(), key=lambda v: (abs(v - first), v)):
        need = players - len(chosen)
        if need <= 0:
            break
        cand = train[lv == x]
        chosen.extend(int(c) for c in rng.choice(cand, min(need, len(cand)), replace=False))
    if len(chosen) < players:
        raise ValueError(f"same-level draw: {len(chosen)} training players, {players} asked")
    return chosen


def neighbor_draw(rng: np.random.Generator, train: Sequence[int], neighbors: np.ndarray, players: int,
                  group: int = 16, pick: int = 0) -> list[int]:
    """A step's ``players`` training players in groups of look-alikes: a random training player
    and his nearest neighbours (``neighbors[p]``, nearest first) up to ``group`` players, then
    another group, until ``players``. A player already drawn is skipped. ``pick`` > 0 takes a
    group's look-alikes in a random order from the anchor's ``pick`` nearest (on down the rest of
    the list, nearest first, when too few of them are left), so an anchor meets other look-alikes
    each time; 0 keeps the nearest-first draw."""
    pool = np.asarray(train)
    ok = set(pool.tolist())
    chosen: list[int] = []
    seen: set[int] = set()
    while len(chosen) < players:
        a = int(rng.choice(pool))
        if a in seen:
            continue
        row = neighbors[a]
        if pick:
            row = np.concatenate([rng.permutation(row[:pick]), row[pick:]])
        take = 0
        for q in (a, *(int(v) for v in row)):
            if q in seen or q not in ok:
                continue
            chosen.append(q)
            seen.add(q)
            take += 1
            if take == group or len(chosen) == players:
                break
    return chosen


def ext_share_draw(rng: np.random.Generator, ext_ids: list[int], own_ids: list[int], n_ext: int,
                   players: int) -> list[int]:
    """``--ext-frac``: a step's players, ``n_ext`` of the added identities and
    ``players - n_ext`` of the own training players, each drawn without replacement, so the
    added identities meet each other as negatives."""
    return (list(rng.choice(ext_ids, n_ext, replace=False))
            + list(rng.choice(own_ids, players - n_ext, replace=False)))


def embed_games(net: nn.Module, cfg: dict, data: Moves, gids: np.ndarray,
                rng: np.random.Generator | None) -> torch.Tensor:
    if cfg["head"] == "move":
        x, ply, mk = data.padded(gids, rng)
        return net(x, ply, mk)
    return net(data.avg[torch.from_numpy(gids).to(data.device)])


def arc_loss(e: torch.Tensor, labels: torch.Tensor, centers: torch.Tensor, scale: float,
             margin: float) -> torch.Tensor:
    """Every game against every training player's learnt centre (cosine, all classes) with the
    own class at ``cos(theta + margin)`` (ArcFace's additive angular margin;
    past ``pi - margin``, where that turns back up, ArcFace's linear stand-in). ``e`` ``(N, D)``
    normalised, ``labels`` ``(N,)`` the training players' indices, ``centers`` ``(C, D)``."""
    cos = (e @ F.normalize(centers, dim=-1).T).float()
    if margin > 0:
        own = cos.gather(1, labels[:, None]).clamp(-1 + 1e-7, 1 - 1e-7)
        shifted = own * math.cos(margin) - (1 - own * own).sqrt() * math.sin(margin)
        shifted = torch.where(own > math.cos(math.pi - margin), shifted,
                              own - math.sin(math.pi - margin) * margin)
        cos = cos.scatter(1, labels[:, None], shifted)
    return F.cross_entropy(scale * cos, labels)


def ridge_loss(e: torch.Tensor, refs: int, sizes: tuple[int, ...] = (1, 2, 3, 5),
               lam: float = 1.0, scale: float = 10.0) -> torch.Tensor:
    """The reading's per-pool classifier made differentiable. Of each of the P players' ``G``
    games the first ``refs`` are references: standardised on themselves (mean,
    population spread), they fit a ridge regression onto the one-hot player
    (``W = solve(X'X/n + lam I, X'Y/n)``, never inverted); the next ``max(sizes)`` are queries,
    standardised with the references' statistics, each scored ``scale * QW``. For every size q
    the first q query games' scores are summed and told against the P players (cross entropy,
    all sizes pooled, as ``style.exam_loss``). The gradient runs through the solve and through
    both sides. ``e`` ``(P, G, D)``."""
    p, g, d = e.shape
    if g < refs + max(sizes):
        raise ValueError(f"ridge_loss needs {refs + max(sizes)} games a player, got {g}")
    x = e[:, :refs].reshape(p * refs, d).float()
    mu, sd = x.mean(0), x.var(0, correction=0).add(1e-12).sqrt() + 1e-6
    x = (x - mu) / sd
    q = (e[:, refs:refs + max(sizes)].float() - mu) / sd
    who = torch.arange(p, device=e.device)
    y = F.one_hot(who.repeat_interleave(refs), p).float()
    n = x.shape[0]
    w = torch.linalg.solve(x.T @ x / n + lam * torch.eye(d, device=e.device), x.T @ y / n)
    z = scale * (q @ w)
    logits = torch.cat([z[:, :k].sum(1) for k in sizes])
    return F.cross_entropy(logits, who.repeat(len(sizes)))


def split_draw(rng: np.random.Generator, train: Sequence[int], games: list[np.ndarray], players: int,
               frac: float, k: int, per: int) -> tuple[list[int], np.ndarray]:
    """A step's slots with some players split into ``k`` pseudo identities. About ``frac`` of the
    ``players`` slots go to split players (whole groups of ``k``), each drawn from the training
    players with at least ``k * per`` games; the other slots are single players (not split ones).
    Returns the slot owners (a split player listed ``k`` times in a row) and each slot's group id
    (the slot's owner), so slots of one group are siblings."""
    elig = np.asarray([p for p in train if len(games[p]) >= k * per])
    n_split = min(round(frac * players) // k, len(elig))
    sp = rng.choice(elig, n_split, replace=False) if n_split else np.zeros(0, np.int64)
    rest = np.setdiff1d(np.asarray(train), sp)
    single = rng.choice(rest, players - k * n_split, replace=False)
    owners = [int(p) for p in sp for _ in range(k)] + [int(p) for p in single]
    return owners, np.asarray(owners)


def split_gids(data: Moves, owners: list[int], k: int, per: int, rng: np.random.Generator,
               parts: dict[int, list[np.ndarray]] | None = None) -> np.ndarray:
    """The games of each slot; a split player's ``k`` slots get disjoint games (one draw of
    ``k * per`` without replacement, cut in ``k``). ``parts`` (``--split-fixed``): a split player's
    games cut once for the whole run (``fixed_parts``); slot j then draws ``per`` of part j."""
    out, i = [], 0
    while i < len(owners):
        p = owners[i]
        n = 1
        while i + n < len(owners) and owners[i + n] == p:
            n += 1
        if n == 1:
            out.append(data.batch([p], per, rng))
        elif parts is not None:
            out += [rng.choice(parts[p][j], per, replace=False) for j in range(n)]
        else:
            out.append(rng.choice(data.games[p], n * per, replace=False))
        i += n
    return np.concatenate(out)


def fixed_parts(games: list[np.ndarray], players: Sequence[int], k: int, per: int, seed: int
                ) -> dict[int, list[np.ndarray]]:
    """``--split-fixed``: every training player with at least ``k * per`` games cut once, at
    random (its own seeded stream), into ``k`` parts of (nearly) equal size; the parts stay the
    same for the whole run (a split player's slot j always draws from part j)."""
    rng = np.random.default_rng(derive_seed(seed, "kgh-split-fixed"))
    return {int(p): np.array_split(rng.permutation(games[p]), k) for p in players if len(games[p]) >= k * per}


def masked_exam_ge2e(e: torch.Tensor, scale: torch.Tensor, refs: int, block: torch.Tensor | None,
                     sizes: tuple[int, ...] = (1, 2, 3, 5)) -> tuple[torch.Tensor, torch.Tensor]:
    """``style.exam_loss`` + ``style.ge2e_loss`` (the same arithmetic) with ``block`` (P, P) bool:
    True leaves that slot out of the softmax (a sibling in --split-mode mask). ``block`` None: the
    plain sum (callers then use the unmasked functions)."""
    p, g, _ = e.shape
    ref = F.normalize(e[:, :refs].mean(1), dim=-1)
    logits = torch.cat([scale * (F.normalize(e[:, refs:refs + q].mean(1), dim=-1) @ ref.T)
                        for q in sizes]).float()
    if block is not None:
        logits = logits.masked_fill(block.repeat(len(sizes), 1), float("-inf"))
    target = torch.arange(p, device=e.device).repeat(len(sizes))
    exam = F.cross_entropy(logits, target)
    acc = (logits.argmax(1) == target).float().mean()
    total = e.sum(1)
    cent = F.normalize(total / g, dim=-1)
    own = F.normalize((total[:, None, :] - e) / (g - 1), dim=-1)
    sim = torch.einsum("pgd,kd->pgk", e, cent)
    mask = torch.eye(p, dtype=torch.bool, device=e.device)[:, None, :].expand(p, g, p)
    sim = torch.where(mask, (e * own).sum(-1, keepdim=True).expand(p, g, p), sim)
    glog = (scale * sim).float()
    if block is not None:
        glog = glog.masked_fill(block[:, None, :].expand(p, g, p), float("-inf"))
    ge2e = F.cross_entropy(glog.reshape(p * g, p), torch.arange(p, device=e.device).repeat_interleave(g))
    return exam + ge2e, acc


def masked_mixup(e: torch.Tensor, scale: torch.Tensor, lam: torch.Tensor, perm: torch.Tensor,
                 block: torch.Tensor) -> torch.Tensor:
    """``style.mixup_loss`` (loo off) with siblings left out of the softmax, except the slot the
    game was mixed with (its target)."""
    p = e.shape[0]
    m = F.normalize(lam[:, None, None] * e + (1 - lam[:, None, None]) * e[perm], dim=-1)
    cent = F.normalize(e.mean(1), dim=-1)
    idx = torch.arange(p, device=e.device)
    b = block.clone()
    b[idx, perm] = False
    logits = (scale * torch.einsum("pgd,kd->pgk", m, cent)).float()
    logp = F.log_softmax(logits.masked_fill(b[:, None, :], float("-inf")), dim=-1)
    target = torch.zeros(p, p, device=e.device)
    target[idx, idx] += lam
    target[idx, perm] += 1 - lam
    logp = torch.where(target[:, None, :] > 0, logp, torch.zeros_like(logp))
    return -(logp * target[:, None, :]).sum(-1).mean()


def train(argv: Sequence[str] | None = None) -> int:
    from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

    from aicup_go.player.style import exam_loss, ge2e_loss, lr_factor, mixup_loss

    ap = argparse.ArgumentParser(description="train a K-head on extracted KataGo moves")
    ap.add_argument("--moves", required=True)
    ap.add_argument("--head", choices=("move", "avg"), default="move")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--players", type=int, default=64)
    ap.add_argument("--refs", type=int, default=10)
    ap.add_argument("--cap", type=int, default=128, help="moves a game at most")
    ap.add_argument("--hidden", type=int, default=0, help="0: 256 (move), 512 (avg)")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--save-steps", default="1000,2000")
    ap.add_argument("--stop-at", type=int, default=0,
                    help="stop after this step (the schedule still that of --steps, so "
                         "every checkpoint up to it is the full run's bit for bit; 0: --steps)")
    ap.add_argument("--max-players", type=int, default=0,
                    help="only the first N training players (for a player-count curve)")
    ap.add_argument("--crop", default="",
                    help="LO,HI own moves a training game (a random subset each step)")
    ap.add_argument("--mixup", type=float, default=0.0,
                    help="mixup between players (style.mixup_loss, Beta(a, a))")
    ap.add_argument("--mixup-loo", action="store_true",
                    help="--mixup's centroids leave the mixed game out (mixup_loss loo)")
    ap.add_argument("--arc", default="",
                    help="W,S,M,RAMP: an all-class angular margin loss (arc_loss) "
                         "of weight W, scale S, margin M reached linearly over the first RAMP "
                         "steps (M 0: the all-class loss alone)")
    ap.add_argument("--ridge", type=float, default=0.0,
                    help="the weight of the differentiable ridge loss (ridge_loss)")
    ap.add_argument("--temporal", type=int, default=0,
                    help="self-attention layers over a game's own moves (move head)")
    ap.add_argument("--no-tpos", action="store_true",
                    help="the control for --temporal: the temporal layers without the ply position")
    ap.add_argument("--host-moves", action="store_true",
                    help="keep the moves in host memory (more than the device holds)")
    ap.add_argument("--more-moves", default="",
                    help="a `kg_head more` dir of --moves, its games added to each player's "
                         "(or DIR1,DIR2 with DIR2 drawn --after DIR1)")
    ap.add_argument("--more-take", type=int, default=0,
                    help="only a seeded random N of each player's more games (0: all)")
    ap.add_argument("--ext-moves", default="",
                    help="a test-extract dir, its candidates added as training identities")
    ap.add_argument("--ext-shuffle", action="store_true",
                    help="a control: --ext-moves' games dealt out again "
                         "to other owners within pool and colour, each keeping its counts")
    ap.add_argument("--ext-pool", type=int, default=-1,
                    help="only this pool of --ext-moves and --unlab-moves (0 public, 1 private)")
    ap.add_argument("--ext-holdout", type=int, default=-1,
                    help="each --ext-moves identity's game at this place left out (fold f), "
                         "so a leave-one-game-out check reads fold f untrained")
    ap.add_argument("--ext-holdout-split", default="",
                    help="each --ext-moves candidate's question games in this split of the "
                         "leave-games-out check left out (split_places; k2s0: 2 games a "
                         "candidate, k3s0: 3), so that split reads untrained; empty (default) "
                         "changes nothing")
    ap.add_argument("--ext-short", action="store_true",
                    help="--ext-moves identities with fewer than refs + QUERY games train "
                         "with their references repeated (at least QUERY + 1 games)")
    ap.add_argument("--ge2e-game-out", action="store_true",
                    help="GE2E's own centroid leaves out every copy of the game "
                         "(--ext-short repeats references), not only the row")
    ap.add_argument("--ext-frac", type=float, default=0.0,
                    help="round(F x players) of each step's players drawn "
                         "from the --ext-moves identities, the rest from the own players; 0 keeps "
                         "the plain draw from every training player")
    ap.add_argument("--level-file", default="",
                    help="a levels.npy, each player of --moves its level "
                         "(the training players first, then the validation players)")
    ap.add_argument("--same-level", type=float, default=0.0,
                    help="the share of steps whose players all come from one level "
                         "(same_level_draw, its own seeded stream); 0 keeps the plain draw")
    ap.add_argument("--neighbor-file", default="",
                    help="a neighbors.npy, each training player's nearest training players")
    ap.add_argument("--neighbor-frac", type=float, default=0.0,
                    help="the share of steps drawn as groups of look-alikes (neighbor_draw, its own "
                         "seeded stream); 0 keeps the plain draw")
    ap.add_argument("--neighbor-group", type=int, default=16,
                    help="players a look-alike group (a random player and his nearest neighbours)")
    ap.add_argument("--neighbor-pick", type=int, default=0,
                    help="a group's look-alikes drawn at random from the anchor's N nearest (N >= "
                         "--neighbor-group - 1); 0 keeps the nearest-first groups bit for bit")
    ap.add_argument("--drop-players", default="",
                    help="a text file of --moves player indices (one a line, '#' "
                         "comments) left out of the training and validation players, after the moves' "
                         "spread (stats) is taken; empty keeps every player")
    ap.add_argument("--split-frac", type=float, default=0.0,
                    help="share of a step's --players slots given to split players: a training "
                         "player with >= K x (refs + QUERY) games takes K slots, each its own disjoint games (a "
                         "pseudo identity); 0 keeps every draw bit for bit")
    ap.add_argument("--split-k", type=int, default=2, help="pseudo identities a split player")
    ap.add_argument("--split-mode", choices=("neg", "mask"), default="neg",
                    help="neg: the siblings are each other's negatives; mask: their scores "
                         "are left out of every softmax (neither negative nor positive)")
    ap.add_argument("--split-mask-from", type=int, default=0,
                    help="from this step on --split-mode mask (the siblings told they are one person "
                         "without merging the slots); 0: never switch")
    ap.add_argument("--split-until", type=int, default=0,
                    help="from this step on no split (merged back: the plain draw); 0: the whole run")
    ap.add_argument("--rewarm-at", type=int, default=0,
                    help="at this step the learning rate warms up again over --warmup steps and a new cosine "
                         "runs to --steps; 0: one schedule")
    ap.add_argument("--unlab-moves", default="",
                    help="a test-extract dir of the official questions' games (each question its own "
                         "group), the unlabelled games of --ent-weight")
    ap.add_argument("--ext-extra", default="",
                    help="a JSON list of {pool, question index, candidate index} (indices in sorted "
                         "id order within the pool, as test-extract numbers them): each question's games (from "
                         "--unlab-moves) appended to that candidate's identity (pseudo labels; --ext-pool's pool only)")
    ap.add_argument("--unlab-held", action="store_true",
                    help="--ext-holdout's left-out games are unlabelled games too (as the questions are)")
    ap.add_argument("--ent-weight", type=float, default=0.0,
                    help="weight of the unlabelled games' assignment entropy over the added "
                         "identities' centres (transductive entropy minimisation); 0 keeps every step bit for bit")
    ap.add_argument("--ent-from", type=int, default=0, help="the first step with the entropy term")
    ap.add_argument("--ent-every", type=int, default=50,
                    help="steps between recomputing the identities' centres (eval mode, no gradient)")
    ap.add_argument("--ent-batch", type=int, default=256, help="unlabelled games a step")
    ap.add_argument("--rewarm-peak", type=float, default=1.0,
                    help="the restarted schedule's peak, a share of --lr")
    ap.add_argument("--split-fixed", action="store_true",
                    help="a split player's games cut once for the whole run, "
                         "not drawn apart again each step")
    ap.add_argument("--ext-extra-from", type=int, default=0,
                    help="the --ext-extra games join their identities only from this step on; "
                         "0: from the start")
    ap.add_argument("--name", default="kgh")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args(argv)
    require_hash_seed()
    state = check_clean(a.allow_dirty)
    seed_everything(a.seed, deterministic=True)
    if a.temporal and a.head != "move":
        raise SystemExit("--temporal needs --head move")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Moves(Path(a.moves), device, a.cap, host=a.host_moves,
                 more=[Path(m) for m in a.more_moves.split(",")] if a.more_moves else None,
                 take=a.more_take,
                 seed=a.seed, ext=Path(a.ext_moves) if a.ext_moves else None,
                 ext_shuffle=a.ext_shuffle, ext_pool=a.ext_pool, ext_holdout=a.ext_holdout,
                 **({"ext_holdout_split": a.ext_holdout_split} if a.ext_holdout_split else {}),
                 **({"unlab": Path(a.unlab_moves)} if a.unlab_moves else {}),
                 **({"ext_extra": Path(a.ext_extra)} if a.ext_extra else {}))
    if a.crop:
        lo, hi = (int(v) for v in a.crop.split(","))
        if not 0 < lo <= hi:
            raise SystemExit("--crop LO,HI with 0 < LO <= HI")
        data.crop = (lo, hi)
    if not 0 <= a.stop_at <= a.steps:
        raise SystemExit("--stop-at: 0 to --steps")
    if a.mixup < 0:
        raise SystemExit("--mixup must be >= 0")
    if a.mixup_loo and not a.mixup:
        raise SystemExit("--mixup-loo needs --mixup")
    arc = None
    if a.arc:
        try:
            aw, asc, am, aramp = (float(v) for v in a.arc.split(","))
        except ValueError:
            raise SystemExit("--arc W,S,M,RAMP") from None
        if not (aw > 0 and asc > 0 and am >= 0 and aramp >= 0 and aramp == int(aramp)):
            raise SystemExit("--arc W,S,M,RAMP with W, S > 0, M >= 0, RAMP a step count")
        arc = (aw, asc, am, int(aramp))
    if a.ridge < 0:
        raise SystemExit("--ridge must be >= 0")
    if a.max_players:
        if not 0 < a.max_players <= len(data.train):
            raise SystemExit(f"--max-players: 1 to {len(data.train)}")
        data.train = data.train[:a.max_players]
    per = a.refs + QUERY
    short = [p for p in data.train + data.val if len(data.games[p]) < per]
    n_own = data.meta["players"] + data.meta["val"]
    ext_ids = [p for p in data.train if p >= n_own]
    own_ids = [p for p in data.train if p < n_own]
    n_ext_step = round(a.ext_frac * a.players)
    if a.ext_frac and not (0 < a.ext_frac < 1 and 0 < n_ext_step <= len(ext_ids)
                           and a.players - n_ext_step <= len(own_ids)):
        raise SystemExit(f"--ext-frac {a.ext_frac}: {n_ext_step} of {a.players} players a step "
                         f"from {len(ext_ids)} added identities")
    if short and not (a.ext_short and min(short) >= n_own
                      and min(len(data.games[p]) for p in short) > QUERY):
        raise SystemExit(f"every player needs {per} games (--ext-short: an added identity "
                         f"{QUERY + 1})")
    mu, sd, amu, asd = data.stats()
    if a.drop_players:  # heads that never trained on these players' games
        if a.arc or a.ext_moves or a.neighbor_frac or a.same_level or a.max_players:
            raise SystemExit("--drop-players with --arc, --ext-moves, --neighbor-frac, --same-level "
                             "or --max-players is not supported")
        lines = Path(a.drop_players).read_text(encoding="utf-8").splitlines()
        drop = {int(t) for t in (s.strip() for s in lines) if t and not t.startswith("#")}
        n_all = data.meta["players"] + data.meta["val"]
        if not drop or min(drop) < 0 or max(drop) >= n_all:
            raise SystemExit(f"--drop-players: indices 0 to {n_all - 1}, at least one")
        data.train = [p for p in data.train if p not in drop]
        data.val = [p for p in data.val if p not in drop]
        print(f"--drop-players: {len(drop)} players left out; {len(data.train)} training, "
              f"{len(data.val)} validation players", flush=True)
    cfg = {"head": a.head, "hidden": a.hidden or (256 if a.head == "move" else 512),
           "dim": a.dim, "refs": a.refs, "cap": a.cap, "maxply": data.meta["reader"]["maxply"]}
    if a.temporal:  # in the config only when on
        cfg.update({"temporal": a.temporal, "tpos": not a.no_tpos})
    net = build_head(cfg, *((mu, sd) if a.head == "move" else (amu, asd))).to(device)
    ema = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(0.999))
    log_scale = nn.Parameter(torch.tensor(math.log(10.0), device=device))
    groups = [{"params": net.parameters(), "weight_decay": a.weight_decay},
              {"params": [log_scale], "weight_decay": 0.0}]
    if arc:  # the training players' centres, drawn apart from every other draw (not saved)
        gen = torch.Generator().manual_seed(derive_seed(a.seed, "kgh-arc"))
        centers = nn.Parameter(torch.randn(len(data.train), a.dim, generator=gen).to(device))
        groups.append({"params": [centers], "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=a.lr)
    if a.split_frac:
        if not (0 < a.split_frac <= 1 and a.split_k >= 2) or a.ext_frac or a.same_level or a.neighbor_frac or a.arc \
                or a.ridge or a.mixup_loo:
            raise SystemExit("--split-frac F (0 < F <= 1, --split-k >= 2) goes without --ext-frac, --same-level, "
                             "--neighbor-frac, --arc, --ridge and --mixup-loo")
    elif a.split_mask_from or a.split_until or a.split_mode != "neg":
        raise SystemExit("--split-mode, --split-mask-from and --split-until need --split-frac")
    if a.rewarm_at and not 0 < a.rewarm_at < a.steps:
        raise SystemExit("--rewarm-at: 1 to --steps - 1")
    if a.rewarm_at:  # a second warm-up and cosine from --rewarm-at
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: lr_factor(s, a.rewarm_at, a.warmup) if s < a.rewarm_at
            else a.rewarm_peak * lr_factor(s - a.rewarm_at, a.steps - a.rewarm_at, a.warmup))
    else:
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, a.steps, a.warmup))
    split_rng = np.random.default_rng(derive_seed(a.seed, "kgh-split"))  # the split draws only
    parts = None
    if a.split_fixed:
        if not a.split_frac:
            raise SystemExit("--split-fixed needs --split-frac")
        parts = fixed_parts(data.games, data.train, a.split_k, per, a.seed)
    if a.split_frac:
        n_elig = sum(len(data.games[p_]) >= a.split_k * per for p_ in data.train)
        if n_elig < round(a.split_frac * a.players) // a.split_k:
            raise SystemExit(f"--split-frac: only {n_elig} training players have {a.split_k * per} games")
        print(f"--split-frac: {n_elig} training players can be split in {a.split_k}", flush=True)
    held_extra: dict[int, np.ndarray] = {}
    if a.ext_extra_from:  # the pseudo-labelled games wait until --ext-extra-from
        if not a.ext_extra or not 0 < a.ext_extra_from < a.steps:
            raise SystemExit("--ext-extra-from needs --ext-extra, 1 to --steps - 1")
        for p_, adds in data.extra_games.items():
            n_add = sum(len(x) for x in adds)
            held_extra[p_] = data.games[p_]
            data.games[p_] = data.games[p_][:len(data.games[p_]) - n_add]
    ent_pool = np.zeros(0, np.int64)
    if a.ent_weight:  # entropy of unlabelled games' assignments
        if a.ent_weight < 0 or not a.ext_moves or not (a.unlab_moves or a.unlab_held) or a.split_frac:
            raise SystemExit("--ent-weight W > 0 needs --ext-moves, --unlab-moves and/or --unlab-held, no --split-frac")
        ent_pool = np.concatenate([data.unlab] + ([data.ext_held] if a.unlab_held else []))
        if len(ent_pool) < a.ent_batch:
            raise SystemExit(f"--ent-batch {a.ent_batch}: only {len(ent_pool)} unlabelled games")
        print(f"--ent-weight: {len(ent_pool)} unlabelled games ({len(data.unlab)} questions' games, "
              f"{len(data.ext_held) if a.unlab_held else 0} held-out), {len(ext_ids)} identities' centres", flush=True)
    elif (a.unlab_moves and not a.ext_extra) or a.unlab_held or a.ent_from:
        raise SystemExit("--unlab-moves (without --ext-extra), --unlab-held and --ent-from need --ent-weight")
    ent_rng = np.random.default_rng(derive_seed(a.seed, "kgh-ent"))  # the entropy term's draws only
    bank = None

    def centres() -> torch.Tensor:
        """Each added identity's centre (its training games, eval mode, no gradient)."""
        net.eval()
        with torch.no_grad():
            gl = [np.asarray(data.games[p_]) for p_ in ext_ids]
            allg = np.concatenate(gl)
            z = torch.cat([embed_games(net, cfg, data, allg[i:i + 256], None) for i in range(0, len(allg), 256)])
            owner = torch.from_numpy(np.repeat(np.arange(len(gl)), [len(g_) for g_ in gl])).to(z.device)
            tot = torch.zeros(len(gl), z.shape[1], device=z.device, dtype=z.dtype).index_add_(0, owner, z)
        net.train()
        return F.normalize(tot, dim=-1)
    tag = f"-p{a.max_players}" if a.max_players else ""
    run = new_run_dir(a.runs, "player",
                      f"{a.name}-{a.head}-{data.meta['role']}{tag}-s{a.seed}")
    write_run_meta(run, vars(a), state)
    rng = np.random.default_rng(derive_seed(a.seed, "kgh-batches"))
    mix_rng = np.random.default_rng(derive_seed(a.seed, "kgh-mixup"))  # --mixup's draws only
    if a.same_level:
        if not a.level_file or not 0 < a.same_level <= 1 or a.ext_frac:
            raise SystemExit("--same-level F (0 < F <= 1) needs --level-file and no --ext-frac")
        levels = np.load(a.level_file)
        if len(levels) != data.meta["players"] + data.meta["val"]:
            raise SystemExit(f"--level-file: {len(levels)} levels, the moves dir has "
                             f"{data.meta['players']} + {data.meta['val']} players")
        level_rng = np.random.default_rng(derive_seed(a.seed, "kgh-same-level"))
    if a.neighbor_frac:
        if (not a.neighbor_file or not 0 < a.neighbor_frac <= 1 or a.ext_frac or a.same_level
                or a.neighbor_group < 2):
            raise SystemExit("--neighbor-frac F (0 < F <= 1) needs --neighbor-file, no --ext-frac or "
                             "--same-level, and --neighbor-group >= 2")
        neighbors = np.load(a.neighbor_file)
        if len(neighbors) != data.meta["players"]:
            raise SystemExit(f"--neighbor-file: {len(neighbors)} rows, the moves dir has "
                             f"{data.meta['players']} training players")
        if a.neighbor_pick and not a.neighbor_group - 1 <= a.neighbor_pick <= neighbors.shape[1]:
            raise SystemExit(f"--neighbor-pick {a.neighbor_pick}: 0, or --neighbor-group - 1 "
                             f"({a.neighbor_group - 1}) to the file's {neighbors.shape[1]} neighbours")
        nb_rng = np.random.default_rng(derive_seed(a.seed, "kgh-neighbors"))
    elif a.neighbor_pick:
        raise SystemExit("--neighbor-pick needs --neighbor-frac")
    vrng = np.random.default_rng(derive_seed(0, "kgh-val"))
    vplayers = data.val[:min(len(data.val), a.players)]
    vbatches = [data.batch(vplayers, per, vrng) for _ in range(4)]
    saves = {int(s) for s in a.save_steps.split(",") if s}
    hist, t0 = [], time.time()

    def save(tag: str) -> None:
        torch.save({"config": cfg, "state_dict": ema.module.state_dict(),
                    "moves": str(a.moves), "moves_meta": data.meta}, run / f"{tag}.pth")

    for step in range(a.steps):
        net.train()
        if held_extra and step == a.ext_extra_from:  # the pseudo-labelled games join now
            for p_, g_ in held_extra.items():
                data.games[p_] = g_
            bank = None  # the identities' centres are taken again with their new games
            print(f"step {step}: --ext-extra games joined {len(held_extra)} identities", flush=True)
        if a.ext_frac:  # a fixed share from the added identities
            players = ext_share_draw(rng, ext_ids, own_ids, n_ext_step, a.players)
        elif a.same_level and level_rng.random() < a.same_level:
            players = same_level_draw(level_rng, data.train, levels, a.players)
        elif a.neighbor_frac and nb_rng.random() < a.neighbor_frac:
            players = neighbor_draw(nb_rng, data.train, neighbors, a.players, a.neighbor_group,
                                    a.neighbor_pick)
        elif a.split_frac and not (a.split_until and step >= a.split_until):
            players, group = split_draw(split_rng, data.train, data.games, a.players, a.split_frac,
                                        a.split_k, per)
        else:
            players = list(rng.choice(data.train, a.players, replace=False))
        block = None
        if a.split_frac and not (a.split_until and step >= a.split_until):
            gids = split_gids(data, players, a.split_k, per, split_rng, parts)
            masked = a.split_mode == "mask" or (a.split_mask_from and step >= a.split_mask_from)
            if masked:
                g_t = torch.from_numpy(group).to(device)
                block = (g_t[:, None] == g_t[None, :]) & ~torch.eye(len(group), dtype=torch.bool, device=device)
        else:
            gids = data.batch(players, per, rng)
        e = embed_games(net, cfg, data, gids, rng).reshape(a.players, per, -1)
        if block is not None:
            loss, acc = masked_exam_ge2e(e, log_scale.exp(), a.refs, block)
        else:
            loss, acc = exam_loss(e, log_scale.exp(), a.refs)
        if block is not None:
            pass  # GE2E is in masked_exam_ge2e
        elif a.ge2e_game_out:
            g2 = torch.from_numpy(gids.reshape(a.players, per)).to(device)
            loss = loss + ge2e_loss(e, log_scale.exp(), g2[:, :, None] == g2[:, None, :])[0]
        else:
            loss = loss + ge2e_loss(e, log_scale.exp())[0]
        if a.mixup > 0:
            lam = torch.from_numpy(mix_rng.beta(a.mixup, a.mixup, a.players)
                                   .astype(np.float32)).to(device)
            perm = torch.from_numpy(mix_rng.permutation(a.players)).to(device)
            if block is not None:  # siblings out of the mixup softmax too
                loss = loss + masked_mixup(e, log_scale.exp(), lam, perm, block)
            else:
                loss = loss + mixup_loss(e, log_scale.exp(), lam, perm, loo=a.mixup_loo)
        extra = {}
        if arc:
            margin = arc[2] * min(1.0, step / arc[3]) if arc[3] else arc[2]
            labels = torch.tensor(players, device=device).repeat_interleave(per)
            extra["arc"] = arc_loss(e.reshape(a.players * per, -1), labels, centers, arc[1],
                                    margin)
            loss = loss + arc[0] * extra["arc"]
        if a.ridge > 0:
            extra["ridge"] = ridge_loss(e, a.refs)
            loss = loss + a.ridge * extra["ridge"]
        if a.ent_weight and step >= a.ent_from:  # unlabelled games' assignment entropy
            if bank is None or (step - a.ent_from) % a.ent_every == 0:
                bank = centres()
            ug = ent_rng.choice(ent_pool, a.ent_batch, replace=False)
            eu = embed_games(net, cfg, data, ug, ent_rng)
            pu = F.softmax((log_scale.exp().detach() * (eu @ bank.T)).float(), dim=-1)
            extra["ent"] = -(pu * torch.log(pu + 1e-12)).sum(-1).mean()
            loss = loss + a.ent_weight * extra["ent"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        ema.update_parameters(net)
        if (step + 1) % 250 == 0 or step + 1 in (a.steps, a.stop_at):
            ema.eval()
            with torch.no_grad():
                v = [exam_loss(embed_games(ema.module, cfg, data, b, None)
                               .reshape(len(vplayers), per, -1), log_scale.exp(), a.refs)[1]
                     .item() for b in vbatches]
            row = {"step": step + 1, "loss": round(loss.item(), 4), "acc": round(acc.item(), 4),
                   **{k: round(t.item(), 4) for k, t in extra.items()},
                   "val_exam_acc": round(float(np.mean(v)), 4),
                   "scale": round(log_scale.exp().item(), 3), "seconds": round(time.time() - t0)}
            hist.append(row)
            print(json.dumps(row), flush=True)
        if step + 1 in saves:
            save(f"step{step + 1}")
        if step + 1 == a.stop_at:
            break
    save("final")
    write_json(run / "summary.json", {"config": cfg, "history": hist, "run": run.name})
    with open(run / "history.csv", "w", encoding="utf-8") as f:
        f.write(",".join(hist[0]) + "\n")
        f.writelines(",".join(str(v) for v in r.values()) + "\n" for r in hist)
    print(f"done: {run}", flush=True)
    return 0


# ----- member ---------------------------------------------------------------------------------

def pool_lr(vec: dict[tuple[str, str], np.ndarray], inp: EpisodeInput, C: float, threads: int,
            max_iter: int = 500) -> dict[str, tuple[list[str], list[str], np.ndarray]]:
    """Per pool: the candidates' game vectors standardised on the pool's candidate games, a
    logistic regression over the candidates (one class each), a question's score the sum over
    its games of the log probability (``kg-lr``'s reading, here on any game vectors)."""
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    res = {}
    for pool, games in inp.candidates.items():
        cands = sorted({g.player_id for g in games})
        col = {c: i for i, c in enumerate(cands)}
        ordered = sorted(games, key=lambda g: (col[g.player_id], g.game_id))
        y = np.array([col[g.player_id] for g in ordered])
        x = np.stack([vec[(g.sgf, g.color)] for g in ordered])
        mu, sd = x.mean(axis=0), x.std(axis=0) + 1e-6
        qs = inp.questions[pool]
        with threadpool_limits(limits=threads):
            clf = LogisticRegression(C=C, max_iter=max_iter)
            clf.fit((x - mu) / sd, y)
            s = np.stack([clf.predict_log_proba(
                (np.stack([vec[(a, c)] for a, c in zip(q.sgfs, q.colors)]) - mu) / sd
            ).sum(axis=0) for q in qs])
        if list(clf.classes_) != list(range(len(cands))):
            raise ValueError(f"kg-head: classes out of order in pool {pool}")
        res[pool] = (cands, [q.question_id for q in qs], s)
    return res


class KHeadMember:
    """Bench predictor for one or more K-head checkpoints (one KataGo pass per exam)."""

    task = "player"

    def __init__(self, checkpoints: dict[str, str], processes: int = 8, C: float = 10.0,
                 threads: int = 1, device: str = "cuda", tta: dict[str, str] | None = None,
                 sur: Sequence[str] | None = None) -> None:
        """``tta``: ``{head: "n:lo:hi"}`` adds a head ``<head>-tta`` whose game vector
        is the mean of the whole game's and ``n`` random subsets of ``lo``..``hi`` own moves
        (drawn from the game's content, so the same in any reading order).

        ``sur``: move heads (``["all"]``: every move head given) that also give
        ``<head>-sur``, the same head with each own move weighted ``sur_weights`` (Human SL's
        probability of the move played, read in the same pass); Human SL heads only."""
        self.paths = dict(checkpoints)
        self.heads = {}
        nets = set()
        for name, p in self.paths.items():
            ck = torch.load(p, map_location="cpu", weights_only=False)
            cfg = ck["config"]
            sd = ck["state_dict"]
            net = build_head(cfg, sd["mu"], sd["sd"])
            net.load_state_dict(sd)
            self.heads[name] = (cfg, net.eval().to(device))
            # a head reads the games with the network its moves were read with
            nets.add(((ck.get("moves_meta") or {}).get("reader") or {}).get("net", HUMAN))
        sur = list(sur or ())
        if sur == ["all"]:
            sur = [n for n, (cfg, _) in self.heads.items() if cfg["head"] == "move"]
        for name in sur:
            if name not in self.heads or self.heads[name][0]["head"] != "move":
                raise ValueError(f"sur {name}: not a move head given ({sorted(self.heads)})")
        for name in sur:
            cfg, net = self.heads[name]
            self.heads[f"{name}-sur"] = ({**cfg, "sur": SUR_FLOOR}, net)
            self.paths[f"{name}-sur"] = self.paths[name]
        for name, spec in (tta or {}).items():
            n, lo, hi = (int(v) for v in spec.split(":"))
            cfg, net = self.heads[name]
            if cfg["head"] != "move" or not (n > 0 and 0 < lo <= hi):
                raise ValueError(f"tta {name}={spec}: a move head and n:lo:hi with 0 < lo <= hi")
            self.heads[f"{name}-tta"] = ({**cfg, "tta": [n, lo, hi]}, net)
            self.paths[f"{name}-tta"] = self.paths[name]
        maxply = {cfg["maxply"] for cfg, _ in self.heads.values()}
        if len(maxply) != 1:
            raise ValueError(f"checkpoints read different plies: {maxply}")
        if len(nets) != 1:
            raise ValueError(f"checkpoints read with different networks: {sorted(nets)}")
        net_name = nets.pop()
        if sur and net_name != HUMAN:
            raise ValueError(f"sur: Human SL heads only (these read with {net_name})")
        self.reader = MoveReader(maxply=maxply.pop(), processes=processes, device=device,
                                 **_net_kw(net_name), **({"pi": True} if sur else {}))
        self.C, self.threads, self.device = float(C), int(threads), device
        self.extras = {k: v for k, v in EXTRA_PARTS.items() if v[-1] <= self.reader.maxply}
        self.cache: dict[str, dict[tuple[str, str], np.ndarray]] = {
            n: {} for n in [*self.heads, *self.extras]}

    def params(self, name: str) -> dict[str, object]:
        if name in self.extras:
            return {"parts": list(self.extras[name]), **self.reader.params(), "C": self.C,
                    "threads": self.threads, "report only": True}
        return {"checkpoint": self.paths[name], "checkpoint_sha256": sha256_file(self.paths[name]),
                **self.heads[name][0], **self.reader.params(), "C": self.C,
                "threads": self.threads}

    def describe(self, member: str) -> dict[str, object]:
        """``params`` of a scored member's name (``<head>-cos``, ``<head>-lr`` or an extra)."""
        if member in self.extras:
            return self.params(member)
        head, how = member.rsplit("-", 1)
        return {**self.params(head), "how": how}

    def embed(self, jobs: Sequence[tuple[str, str]]) -> None:
        todo = sorted(set(jobs))
        dim = {n: cfg["dim"] for n, (cfg, _) in self.heads.items()}
        dim.update({n: 2 * (len(c) - 1) * self.reader.width() for n, c in self.extras.items()})
        vec = {n: np.zeros((len(todo), d)) for n, d in dim.items()}
        with torch.no_grad():
            for n, (cfg, net) in self.heads.items():  # a game without an own move
                # the input width from the head's mean (Human SL 768 / 1,536)
                e = net(*self._empty(net.mu.shape[-1])) if cfg["head"] == "move" else \
                    net(torch.zeros(1, net.mu.shape[-1], device=self.device))
                vec[n][:] = e[0].double().cpu().numpy()
            for gi, x, ply, *pa in self.reader.iter_games(todo):  # pa: [pi] when reader.pi
                for n, (cfg, net) in self.heads.items():
                    if cfg.get("tta"):
                        # without continue, the line below would write the previous head's v here
                        vec[n][gi] = self._tta(net, cfg, x, ply, todo[gi])
                        continue
                    if cfg["head"] == "move":
                        xx = torch.from_numpy(x[:cfg["cap"]].astype(np.float16)).to(self.device)
                        pl = torch.from_numpy(ply[:cfg["cap"]].astype(np.int64)).to(self.device)
                        mk = torch.ones(1, len(pl), dtype=torch.bool, device=self.device)
                        if cfg.get("sur") is None:
                            v = net(xx[None], pl[None], mk)
                        else:  # the same head, expected moves weighted down
                            wt = torch.from_numpy(sur_weights(pa[0][:cfg["cap"]], cfg["sur"]))
                            v = net(xx[None], pl[None], mk, weight=wt.to(self.device)[None])
                    else:
                        v = net(torch.from_numpy(game_average(x, ply)).float()[None]
                                .to(self.device))
                    vec[n][gi] = v[0].double().cpu().numpy()
                for n, cuts in self.extras.items():
                    vec[n][gi] = game_parts(x, ply, cuts)
        for n in vec:
            for gi, job in enumerate(todo):
                self.cache[n][job] = vec[n][gi]

    def _tta(self, net, cfg: dict, x: np.ndarray, ply: np.ndarray, job: tuple[str, str]
             ) -> np.ndarray:
        """The whole game's vector averaged with ``n`` random subsets' (as the training crops)."""
        k, lo, hi = cfg["tta"]
        m = min(len(ply), cfg["cap"])
        seed = int.from_bytes(hashlib.sha256(f"kgh-tta|{job[0]}|{job[1]}".encode()).digest()[:8],
                              "little")
        rr = np.random.default_rng(seed)
        subsets = [np.arange(m)]
        for _ in range(k):
            size = int(rr.integers(lo, hi + 1))
            subsets.append(np.sort(rr.choice(m, size, replace=False)) if m > size
                           else np.arange(m))
        width = max(len(r) for r in subsets)
        xx = torch.zeros(len(subsets), width, x.shape[1], dtype=torch.float16, device=self.device)
        pl = torch.zeros(len(subsets), width, dtype=torch.long, device=self.device)
        mk = torch.zeros(len(subsets), width, dtype=torch.bool, device=self.device)
        xs = torch.from_numpy(x[:m].astype(np.float16)).to(self.device)
        ps = torch.from_numpy(ply[:m].astype(np.int64)).to(self.device)
        for i, r in enumerate(subsets):
            ri = torch.from_numpy(r).to(self.device)
            xx[i, :len(r)], pl[i, :len(r)], mk[i, :len(r)] = xs[ri], ps[ri], True
        v = net(xx, pl, mk).double().mean(0)
        return (v / v.norm().clamp(min=1e-12)).cpu().numpy()

    def _empty(self, width: int = FEAT):
        return (torch.zeros(1, 1, width, device=self.device),
                torch.zeros(1, 1, dtype=torch.long, device=self.device),
                torch.zeros(1, 1, dtype=torch.bool, device=self.device))

    def predict_all(self, inp: EpisodeInput) -> dict[str, dict]:
        """``{name-cos | name-lr: {pool: (cands, qids, scores)}}``."""
        from sklearn.linear_model import LogisticRegression
        from threadpoolctl import threadpool_limits

        self.embed([(g.sgf, g.color) for games in inp.candidates.values() for g in games]
                   + [(s, c) for qs in inp.questions.values() for q in qs
                      for s, c in zip(q.sgfs, q.colors)])
        out: dict[str, dict] = {}
        for n in self.heads:
            cache = self.cache[n]
            cos, lr = {}, {}
            for pool, games in inp.candidates.items():
                cands = sorted({g.player_id for g in games})
                col = {c: i for i, c in enumerate(cands)}
                ordered = sorted(games, key=lambda g: (col[g.player_id], g.game_id))
                y = np.array([col[g.player_id] for g in ordered])
                x = np.stack([cache[(g.sgf, g.color)] for g in ordered])
                qs = inp.questions[pool]
                qx = [np.stack([cache[(s, c)] for s, c in zip(q.sgfs, q.colors)]) for q in qs]
                cv = np.stack([x[y == i].mean(axis=0) for i in range(len(cands))])
                cv /= np.maximum(np.linalg.norm(cv, axis=1, keepdims=True), 1e-12)
                qv = np.stack([v.mean(axis=0) for v in qx])
                qv /= np.maximum(np.linalg.norm(qv, axis=1, keepdims=True), 1e-12)
                qids = [q.question_id for q in qs]
                cos[pool] = (cands, qids, qv @ cv.T)
                mu, sd = x.mean(axis=0), x.std(axis=0) + 1e-6
                with threadpool_limits(limits=self.threads):
                    clf = LogisticRegression(C=self.C, max_iter=500)
                    clf.fit((x - mu) / sd, y)
                    s = np.stack([clf.predict_log_proba((v - mu) / sd).sum(axis=0) for v in qx])
                if list(clf.classes_) != list(range(len(cands))):
                    raise ValueError(f"kg-head: classes out of order in pool {pool}")
                lr[pool] = (cands, qids, s)
            out[f"{n}-cos"], out[f"{n}-lr"] = cos, lr
        for n in self.extras:
            out[n] = self._pool_lr(self.cache[n], inp)
        return out

    def _pool_lr(self, cache: dict, inp: EpisodeInput) -> dict:
        """``kg-lr``'s per pool logistic on these game vectors."""
        return pool_lr(cache, inp, self.C, self.threads)


class KHeadCached:
    """Upload member (method ``kg-head``): one head's game vectors from a ``cache`` file,
    read as ``-lr`` (``pool_lr``, C 10). ``checkpoint`` must be the head the file was read with."""

    task = "player"

    def __init__(self, features: str, head: str, checkpoint: str, C: float = 10.0,
                 threads: int = 1) -> None:
        self.features, self.head, self.checkpoint = str(features), str(head), str(checkpoint)
        self.C, self.threads = float(C), int(threads)
        self.name = "kg-head"
        with np.load(self.features, allow_pickle=False) as z:
            heads = [str(h) for h in z["head_names"]]
            if self.head not in heads:
                raise ValueError(f"kg-head: {self.features} has no head {self.head!r} ({heads})")
            i = heads.index(self.head)
            want = str(z["head_sha256"][i])
            got = sha256_file(Path(self.checkpoint))
            if got != want:
                raise ValueError(f"kg-head: {self.checkpoint} is not the head {self.features} "
                                 f"was read with ({got[:12]} vs {want[:12]})")
            keys = [str(k) for k in z["keys"]]
            v = np.asarray(z[f"head_{i}"], dtype=np.float64)
        self._stored = dict(zip(keys, v))

    def params(self) -> dict[str, object]:
        return {"features": self.features, "features_sha256": sha256_file(Path(self.features)),
                "head": self.head, "checkpoint": self.checkpoint,
                "checkpoint_sha256": sha256_file(Path(self.checkpoint)), "C": self.C,
                "threads": self.threads, "how": "lr"}

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], list[str], np.ndarray]]:
        from aicup_go.player.kg_lr import job_key

        jobs = {(g.sgf, g.color) for games in inp.candidates.values() for g in games}
        jobs |= {(s, c) for qs in inp.questions.values() for q in qs
                 for s, c in zip(q.sgfs, q.colors)}
        missing = [j for j in jobs if job_key(*j) not in self._stored]
        if missing:
            raise ValueError(f"kg-head: {len(missing)} games are not in {self.features}")
        return pool_lr({j: self._stored[job_key(*j)] for j in jobs}, inp, self.C, self.threads)


def cache_main(argv: Sequence[str] | None = None) -> int:
    """``cache``: every candidate and question game of a test folder read once with the heads;
    saved as ``kg_lr``'s features file (``keys``, ``x`` = the 1,536 parts of ply < 160,
    ``settings``) plus ``head_names``, ``head_sha256`` and ``head_<i>`` (each head's vectors), the
    content digest beside it (``<out>.digest``). ``--tta name=n:lo:hi`` adds the head
    ``<name>-tta`` (``KHeadMember``'s test-time crops; its checkpoint digest is ``name``'s).
    ``--sur name`` (``--sur all``: every move head) adds ``<name>-sur`` the same way (expected
    moves weighted down, ``KHeadMember``'s ``sur``)."""
    import hashlib

    from aicup_go.bench.layout import candidates_file, player_test_file
    from aicup_go.player.kg_lr import KataGoPoolLR, content_digest, job_key
    from aicup_go.submit.formats import read_candidates, read_questions

    ap = argparse.ArgumentParser(prog="python -m aicup_go.player.kg_head cache")
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", action="append", required=True, help="name=path")
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tta", action="append", default=[],
                    help="name=n:lo:hi adds the head <name>-tta (test-time crops)")
    ap.add_argument("--sur", action="append", default=[],
                    help="a --ckpt name (or all) that also gives <name>-sur")
    a = ap.parse_args(argv)
    require_hash_seed()
    seed_everything(0, deterministic=True)
    torch.backends.cudnn.benchmark = False
    d = Path(a.test_dir)
    jobs = set()
    for pool in ("pub", "priv"):
        jobs |= {(g.sgf, g.color) for g in read_candidates(d / candidates_file(pool))}
        jobs |= {(s, c) for q in read_questions(d / player_test_file(pool))
                 for s, c in zip(q.sgfs, q.colors)}
    ckpts = dict(x.split("=", 1) for x in a.ckpt)
    t = time.time()
    m = KHeadMember(ckpts, processes=a.processes, device=a.device,
                    tta=dict(x.split("=", 1) for x in a.tta), **({"sur": a.sur} if a.sur else {}))
    if m.reader.net_name != HUMAN:  # the file also holds kg-lr's Human SL features
        raise SystemExit(f"kg-head cache: Human SL heads only (these read with {m.reader.net_name})")
    if "kg-lr2" not in m.extras:
        raise ValueError("kg-head cache: the heads must read at least ply 160 (kg-lr's parts)")
    order = sorted(jobs)
    m.embed(order)
    keys = [job_key(*j) for j in order]
    if len(set(keys)) != len(keys):
        raise ValueError("kg-head cache: two games share a key")
    x = np.stack([m.cache["kg-lr2"][j] for j in order]).astype(np.float64)
    settings = {**KataGoPoolLR(device="cpu").settings(),
                "reader": "kg_head.MoveReader", "reader_maxply": m.reader.maxply}
    settings = json.dumps(settings, sort_keys=True)
    names = sorted(m.heads)  # the checkpoints' names, and <name>-tta for each --tta
    heads = [np.stack([m.cache[n][j] for j in order]).astype(np.float64) for n in names]
    shas = [sha256_file(Path(m.paths[n])) for n in names]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, keys=np.array(keys), x=x, settings=np.array(settings),
             head_names=np.array(names), head_sha256=np.array(shas),
             **{f"head_{i}": v for i, v in enumerate(heads)})
    h = hashlib.sha256(content_digest(keys, x, settings).encode("ascii"))
    for n, sha, v in zip(names, shas, heads):
        h.update(f"{n}:{sha}".encode("ascii"))
        h.update(np.ascontiguousarray(v).tobytes())
    digest = h.hexdigest()
    out.with_name(out.name + ".digest").write_text(digest + "\n", encoding="ascii")
    print(json.dumps({"games": len(keys), "heads": names, "seconds": round(time.time() - t),
                      "digest": digest}))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    cmds = {"extract": extract, "merge": merge, "more": more, "train": train,
            "cache": cache_main, "test-extract": test_extract}
    if not args or args[0] not in cmds:
        raise SystemExit(f"usage: kg_head {{{'|'.join(cmds)}}} ...")
    return cmds[args[0]](args[1:])


if __name__ == "__main__":
    raise SystemExit(main())
