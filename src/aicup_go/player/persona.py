"""Personal vectors: tell who played the query moves by how well each candidate predicts them.

The frozen level network of ``rank.levelnet2`` (``rb-net2``) takes a 16-number personal vector.
Each candidate gets a vector fitted on (up to ``max_games`` of) his reference games, at the level
they fit best; a question's score is the mean log-probability of its own moves under that level
and vector. Controls: ``vector=False`` (level only) and ``shuffle_refs``.
"""

from __future__ import annotations

import hashlib
import multiprocessing
from collections import defaultdict
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.common.repro import derive_seed
from aicup_go.common.runs import sha256_file
from aicup_go.common.windows import style_windows_job
from aicup_go.rank.levelnet import ALL, split_windows
from aicup_go.rank.levelnet2 import LevelNet2


def trunk_features(net: LevelNet2, windows: Sequence[np.ndarray], device: torch.device,
                   batch: int = 1024) -> tuple[torch.Tensor, torch.Tensor]:
    """The trunk's features (bfloat16 on CUDA) and the moves played, of all games' own moves."""
    hs, ts = [], []
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    with torch.no_grad():
        for w in windows:
            if not len(w):
                continue
            x, t = split_windows(w)
            for i in range(0, len(x), batch):
                xb = torch.from_numpy(np.ascontiguousarray(x[i:i + batch])).to(device).float()
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    hs.append(net.trunk(xb).to(dtype))
            ts.append(torch.from_numpy(t).to(device))
    if not hs:
        return (torch.zeros(0, net.point.in_channels, 19, 19, device=device, dtype=dtype),
                torch.zeros(0, dtype=torch.long, device=device))
    return torch.cat(hs), torch.cat(ts)


def head_logits(net: LevelNet2, h: torch.Tensor, level: int, vec: torch.Tensor) -> torch.Tensor:
    mod = net.film_level(net.level.weight[level]) + net.film_player(vec)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=h.device.type == "cuda"):
        return net.head(h, mod.expand(len(h), -1)).float()


def mean_loglik(net: LevelNet2, h: torch.Tensor, t: torch.Tensor, level: int,
                vec: torch.Tensor, chunk: int = 4096) -> float:
    """Mean log-probability of the moves played."""
    if not len(t):
        return 0.0
    total = 0.0
    with torch.no_grad():
        for i in range(0, len(t), chunk):
            z = head_logits(net, h[i:i + chunk], level, vec)
            total -= float(F.cross_entropy(z, t[i:i + chunk], reduction="sum"))
    return total / len(t)


def best_level(net: LevelNet2, h: torch.Tensor, t: torch.Tensor) -> int:
    zero = torch.zeros(net.player.embedding_dim, device=h.device)
    return int(np.argmax([mean_loglik(net, h, t, lv, zero)
                          for lv in range(net.level.num_embeddings)]))


def fit_vector(net: LevelNet2, h: torch.Tensor, t: torch.Tensor, level: int, steps: int,
               lr: float, l2: float) -> torch.Tensor:
    """The personal vector (starting at 0) that fits the moves best, with the training penalty."""
    vec = torch.zeros(net.player.embedding_dim, device=h.device, requires_grad=True)
    if not len(t):
        return vec.detach()
    opt = torch.optim.Adam([vec], lr=lr)
    for _ in range(steps):
        loss = F.cross_entropy(head_logits(net, h, level, vec), t) + l2 * (vec ** 2).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return vec.detach()


def candidate_mods(net: LevelNet2, levels: torch.Tensor, vecs: torch.Tensor) -> torch.Tensor:
    """``(k, 2C)`` head modulations of k candidates (level and personal vector)."""
    return net.film_level(net.level.weight[levels]) + net.film_player(vecs)


def score_candidates(net: LevelNet2, h: torch.Tensor, t: torch.Tensor, mods: torch.Tensor,
                     budget: int = 8000) -> torch.Tensor:
    """``(k,)`` mean log-probabilities of the moves ``t`` under each modulation: a few
    candidates at a time (about ``budget`` rows on the device), one result for the caller to
    read at the end (no wait per candidate)."""
    k, n = len(mods), len(t)
    if not n:
        return torch.zeros(k, device=mods.device)
    step = max(1, budget // n)
    out = []
    with torch.no_grad():
        for a in range(0, k, step):
            m = mods[a:a + step]
            rows = len(m)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=h.device.type == "cuda"):
                z = net.head(h.repeat(rows, 1, 1, 1), m.repeat_interleave(n, 0)).float()
            lp = -F.cross_entropy(z, t.repeat(rows), reduction="none")
            out.append(lp.view(rows, n).mean(1))
    return torch.cat(out)


def fit_vectors(net: LevelNet2, hs: list[torch.Tensor], ts: list[torch.Tensor],
                levels: list[int], steps: int, lr: float, l2: float) -> torch.Tensor:
    """``(k, dim)`` personal vectors of k candidates fitted together: each candidate's loss (his
    mean cross-entropy plus the penalty) depends only on his own vector, and Adam updates every
    number on its own, so this gives each candidate what ``fit_vector`` gives him alone."""
    device = hs[0].device
    k = len(hs)
    vecs = torch.zeros(k, net.player.embedding_dim, device=device, requires_grad=True)
    keep = [i for i in range(k) if len(ts[i])]
    if not keep:
        return vecs.detach()
    h = torch.cat([hs[i] for i in keep])
    t = torch.cat([ts[i] for i in keep])
    owner = torch.cat([torch.full((len(ts[i]),), j, device=device) for j, i in enumerate(keep)])
    count = torch.tensor([float(len(ts[i])) for i in keep], device=device)
    lv = torch.tensor([levels[i] for i in keep], device=device)
    idx = torch.tensor(keep, device=device)
    opt = torch.optim.Adam([vecs], lr=lr)
    for _ in range(steps):
        mods = candidate_mods(net, lv, vecs[idx])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            z = net.head(h, mods[owner]).float()
        ce = F.cross_entropy(z, t, reduction="none")
        per = torch.zeros(len(keep), device=device).index_add_(0, owner, ce) / count
        loss = per.sum() + l2 * (vecs[idx] ** 2).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return vecs.detach()


def best_levels(net: LevelNet2, hs: list[torch.Tensor], ts: list[torch.Tensor]) -> list[int]:
    """Each candidate's level: the one his moves fit best with the personal vector at 0."""
    n_lv = net.level.num_embeddings
    zero = torch.zeros(n_lv, net.player.embedding_dim, device=hs[0].device)
    mods = candidate_mods(net, torch.arange(n_lv, device=hs[0].device), zero)
    return [int(score_candidates(net, h, t, mods).argmax()) if len(t) else 0
            for h, t in zip(hs, ts)]


class PersonaPlayer:
    """Bench predictor (method ``persona``, ``--checkpoint`` an ``rb-net2`` checkpoint)."""

    task = "player"

    def __init__(self, checkpoint: str, steps: int = 150, lr: float = 0.05, max_games: int = 20,
                 vector: bool = True, shuffle_refs: bool = False, processes: int = 8,
                 block: int = 16, fit_block: int = 4) -> None:
        self.checkpoint, self.steps, self.lr = checkpoint, int(steps), float(lr)
        self.max_games, self.vector, self.shuffle_refs = int(max_games), bool(vector), \
            bool(shuffle_refs)
        self.processes, self.block, self.fit_block = int(processes), int(block), int(fit_block)
        self.name = "persona"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(checkpoint, map_location="cpu")
        cfg = ck["config"]
        self.l2 = float(cfg["player_l2"])
        self.net = LevelNet2(cfg["channels"], cfg["blocks"], cfg["level_dim"], ck["players"],
                             cfg["player_dim"])
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval().to(self.device)
        for q in self.net.parameters():
            q.requires_grad_(False)
        # a candidate's (level, vector), cached by the content of his reference games
        self.cache: dict[bytes, tuple[int, torch.Tensor]] = {}

    def params(self) -> dict[str, object]:
        return {"checkpoint": self.checkpoint, "checkpoint_sha256": sha256_file(self.checkpoint),
                "steps": self.steps, "lr": self.lr, "max_games": self.max_games,
                "vector": self.vector, "shuffle_refs": self.shuffle_refs}

    def _chosen(self, games: list[tuple[str, str]]) -> list[tuple[str, str]]:
        """``max_games`` of a candidate's games, by a hash of their content (0: all)."""
        if not self.max_games or len(games) <= self.max_games:
            return games
        return sorted(games, key=lambda g: hashlib.blake2b(
            f"persona|{g[0]}|{g[1]}".encode(), digest_size=8).digest())[:self.max_games]

    def _windows(self, pool, games: list[tuple[str, str]]) -> list[np.ndarray]:
        jobs = [(s, c, 0, ALL) for s, c in games]
        if pool is None:
            return [style_windows_job(j) for j in jobs]
        return pool.map(style_windows_job, jobs, chunksize=4)

    def _models(self, pool, by_cand: dict[str, list[tuple[str, str]]], cands: list[str]
                ) -> dict[str, tuple[int, torch.Tensor]]:
        """(level, personal vector) of every candidate, a block of candidates at a time."""
        keys = {c: hashlib.blake2b("\n".join(f"{s}|{col}" for s, col in sorted(by_cand[c]))
                                   .encode(), digest_size=16).digest() for c in cands}
        todo = [c for c in cands if keys[c] not in self.cache]
        for b in range(0, len(todo), self.block):
            block = todo[b:b + self.block]
            games = [self._chosen(by_cand[c]) for c in block]
            wins = self._windows(pool, [g for gs in games for g in gs])
            at, feats = 0, []
            for gs in games:
                feats.append(trunk_features(self.net, wins[at:at + len(gs)], self.device))
                at += len(gs)
            hs, ts = [f[0] for f in feats], [f[1] for f in feats]
            levels = best_levels(self.net, hs, ts)
            for a in range(0, len(block), self.fit_block):
                sl = slice(a, a + self.fit_block)
                vecs = (fit_vectors(self.net, hs[sl], ts[sl], levels[sl], self.steps, self.lr,
                                    self.l2) if self.vector else
                        torch.zeros(len(block[sl]), self.net.player.embedding_dim,
                                    device=self.device))
                for c, lv, v in zip(block[sl], levels[sl], vecs):
                    self.cache[keys[c]] = (lv, v)
            del hs, ts, feats
        return {c: self.cache[keys[c]] for c in cands}

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], list[str], np.ndarray]]:
        out = {}
        ctx = multiprocessing.get_context("forkserver")
        pool = ctx.Pool(self.processes) if self.processes > 1 else None
        try:
            for name, games in inp.candidates.items():
                labels = [g.player_id for g in games]
                if self.shuffle_refs:
                    rng = np.random.default_rng(derive_seed(0, "persona-shuffle-refs", name))
                    labels = [labels[i] for i in rng.permutation(len(labels))]
                by_cand: dict[str, list[tuple[str, str]]] = defaultdict(list)
                for g, label in zip(games, labels, strict=True):
                    by_cand[label].append((g.sgf, g.color))
                cands = sorted(by_cand)
                models = self._models(pool, by_cand, cands)
                qs = inp.questions[name]
                scores = np.zeros((len(qs), len(cands)))
                mods = candidate_mods(
                    self.net, torch.tensor([models[c][0] for c in cands], device=self.device),
                    torch.stack([models[c][1] for c in cands]))
                for b in range(0, len(qs), self.block):
                    block = qs[b:b + self.block]
                    wins = self._windows(pool, [(s, c) for q in block
                                                for s, c in zip(q.sgfs, q.colors)])
                    at = 0
                    for i, q in enumerate(block, start=b):
                        h, t = trunk_features(self.net, wins[at:at + len(q.sgfs)], self.device)
                        at += len(q.sgfs)
                        scores[i] = score_candidates(self.net, h, t, mods).double().cpu().numpy()
                out[name] = (cands, [q.question_id for q in qs], scores)
        finally:
            if pool is not None:
                pool.close()
                pool.join()
        return out
