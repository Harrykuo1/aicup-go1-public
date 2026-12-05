"""KataGo Human SL's reading of a player's own moves as a `player` member (``kg-lr``).

The frozen Human SL network (``rank_1k``) reads each own move before ply ``maxply``: the trunk's
map at the point played (``h``) and ``h`` minus its policy-weighted mean (``dev``), averaged over
the opening and the rest (1,536 features). Per pool, a logistic regression over the candidates
(C 10) is fitted on their reference games; ``cache`` reads a test folder's features once.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.common.runs import sha256_file

PARTS = ("h_open", "h_mid", "dev_open", "dev_mid")
WIDTH = 384
_CONFIG: dict | None = None


def job_key(sgf: str, colour: str) -> str:
    """A features file's key of one game read for one colour: the SGF text's SHA-256 and it."""
    return hashlib.sha256(sgf.encode("utf-8")).hexdigest() + ":" + colour


def content_digest(keys: Sequence[str], x: np.ndarray, settings: str) -> str:
    """SHA-256 over a features file's content (not the zip's bytes)."""
    h = hashlib.sha256(settings.encode("utf-8"))
    for k in keys:
        h.update(k.encode("ascii") + b"\n")
    h.update(np.ascontiguousarray(x, dtype=np.float64).tobytes())
    return h.hexdigest()


def _init(config: dict) -> None:
    global _CONFIG
    _CONFIG = config


def own_positions(job: tuple):
    """``(sgf, colour, maxply)`` -> the network inputs before each own move (not a pass) of the
    first ``maxply`` plies: packed planes, globals, the point played and its ply; None when there
    is none. A move KataGo's board rejects ends the game there. An optional fourth item is White's
    komi for this game (``HD[1]`` games have none); without it the rules stay Japanese 6.5."""
    from aicup_go.common.moves import PASS, game_points
    from aicup_go.katago import humannet

    humannet.katago_path()
    from katago.game.board import Board, IllegalMoveError
    from katago.game.features import Features
    from katago.game.gamestate import GameState

    sgf, colour, maxply = job[:3]
    komi = job[3] if len(job) > 3 else None
    feats = Features(_CONFIG, humannet.POS)
    colors, points = game_points(sgf)
    me = 1 if colour == "W" else 0
    rules = GameState.RULES_JAPANESE if komi is None else {**GameState.RULES_JAPANESE, "whiteKomi": float(komi)}
    gs = GameState(humannet.POS, rules)
    bins, globs, tgt, ply = [], [], [], []
    for t in range(min(len(points), maxply)):
        pt = int(points[t])
        if int(colors[t]) == me and pt != PASS:
            b, g = gs.get_input_features(feats)
            bins.append(np.packbits(b[0].astype(bool).reshape(-1)))
            globs.append(g[0].astype(np.float32))
            tgt.append(pt)
            ply.append(t)
        loc = Board.PASS_LOC if pt == PASS else gs.board.loc(pt % humannet.POS, pt // humannet.POS)
        try:
            gs.play(Board.WHITE if colors[t] else Board.BLACK, loc)
        except IllegalMoveError:
            break
    if not bins:
        return None
    return (np.stack(bins), np.stack(globs), np.array(tgt, np.int64), np.array(ply, np.int64))


class KataGoPoolLR:
    """Bench predictor (method ``kg-lr``). The network runs in float32 (TF32 kernels) with
    deterministic algorithms, in fixed batches in the sorted order of the games, and the BLAS
    threads are held at ``threads``, so a rerun on the same machine gives the same bits."""

    task = "player"

    def __init__(self, profile: str = "rank_1k", maxply: int = 160, split: int = 60,
                 C: float = 10.0, max_iter: int = 500, threads: int = 1, processes: int = 8,
                 batch: int = 256, flush: int = 4096, device: str = "cuda",
                 features: str | None = None, parts: Sequence[str] | None = None) -> None:
        self.profile, self.maxply, self.split = str(profile), int(maxply), int(split)
        self.C, self.max_iter, self.threads = float(C), int(max_iter), int(threads)
        self.processes, self.batch, self.flush = int(processes), int(batch), int(flush)
        self.device = device
        self.name = "kg-lr"
        self.cache: dict[tuple[str, str], np.ndarray] = {}
        self._net = None
        self.features = features
        # the classifier may read only some parts (e.g. dev_open, dev_mid at C 0.1)
        self.parts = tuple(parts) if parts is not None else PARTS
        if not self.parts or len(set(self.parts)) != len(self.parts) \
                or not set(self.parts) <= set(PARTS):
            raise ValueError(f"kg-lr: parts must be distinct names from {PARTS}, got {parts}")
        self._cols = np.concatenate([np.arange(PARTS.index(p) * WIDTH, (PARTS.index(p) + 1) * WIDTH)
                                     for p in self.parts])
        self._stored: dict[str, np.ndarray] | None = None
        if features is not None:
            self._stored = self._load(features)

    def settings(self) -> dict[str, object]:
        """What a features file must have been read with to stand in for the network."""
        from aicup_go.katago.humannet import dict_checkpoint
        return {"checkpoint_sha256": sha256_file(dict_checkpoint()), "profile": self.profile,
                "maxply": self.maxply, "split": self.split, "parts": list(PARTS),
                "width": WIDTH}

    def _load(self, path: str) -> dict[str, np.ndarray]:
        with np.load(path, allow_pickle=False) as z:
            keys, x, settings = [str(k) for k in z["keys"]], z["x"], str(z["settings"])
        mine = self.settings()
        theirs = json.loads(settings)
        if {k: theirs.get(k) for k in mine} != mine:
            raise ValueError(f"kg-lr: {path} was read with {theirs}, this member needs {mine}")
        if x.shape != (len(keys), len(PARTS) * WIDTH) or len(set(keys)) != len(keys):
            raise ValueError(f"kg-lr: {path} has a malformed table")
        return dict(zip(keys, np.asarray(x, dtype=np.float64)))

    def net(self):
        if self._net is None:
            from aicup_go.katago.humannet import HumanNet
            self._net = HumanNet(device=self.device, deterministic=True)
        return self._net

    def params(self) -> dict[str, object]:
        from aicup_go.katago.humannet import dict_checkpoint
        ck = dict_checkpoint()
        out = {"checkpoint": str(ck), "checkpoint_sha256": sha256_file(ck),
               "profile": self.profile, "maxply": self.maxply, "split": self.split,
               "C": self.C, "max_iter": self.max_iter, "threads": self.threads,
               "batch": self.batch, "flush": self.flush, "float": "fp32 (tf32 kernels)"}
        if self.parts != PARTS:
            out["parts"] = list(self.parts)
        if self.features is not None:
            out["features"] = str(self.features)
            out["features_sha256"] = sha256_file(Path(self.features))
        return out

    def _read(self, chunk: list[tuple[int, tuple]], out: np.ndarray) -> None:
        """The network over one chunk of games' positions; their features into ``out``."""
        import torch
        from katago.train.model_pytorch import ExtraOutputs

        net = self.net()
        bias = net.profile_bias((self.profile,))[0]
        bins = np.concatenate([r[0] for _, r in chunk])
        glob = np.concatenate([r[1] for _, r in chunk])
        tgt = np.concatenate([r[2] for _, r in chunk])
        hs, ds = [], []
        with torch.no_grad():
            for i in range(0, len(bins), self.batch):
                xb, xg = net.inputs(bins[i:i + self.batch], glob[i:i + self.batch])
                eo = ExtraOutputs(["trunkfinal"])
                pol = net.model(xb, xg, input_meta=bias.expand(len(xb), -1),
                                extra_outputs=eo)[0][0][:, 0, :]
                tf = eo.returned["trunkfinal"].flatten(2)  # (n, 384, 361)
                t = torch.from_numpy(tgt[i:i + self.batch]).to(net.device)
                h = tf[torch.arange(len(t), device=net.device), :, t]
                occupied = (xb[:, 1] + xb[:, 2]).reshape(len(xb), -1) > 0
                pi = torch.softmax(pol[:, :361].masked_fill(occupied, float("-inf")), dim=1)
                expect = (tf * pi[:, None, :]).sum(dim=2)
                hs.append(h.double().cpu().numpy())
                ds.append((h - expect).double().cpu().numpy())
        h, dv = np.concatenate(hs), np.concatenate(ds)
        k = 0
        for gi, (_, _, tg, ply) in chunk:
            n = len(tg)
            for j, (part, sel) in enumerate((("open", ply < self.split),
                                             ("mid", ply >= self.split))):
                if sel.any():
                    out[gi, j * WIDTH:(j + 1) * WIDTH] = h[k:k + n][sel].mean(axis=0)
                    out[gi, (2 + j) * WIDTH:(3 + j) * WIDTH] = dv[k:k + n][sel].mean(axis=0)
            k += n

    def embed(self, jobs: Sequence[tuple[str, str]]) -> None:
        """Fill ``cache[(sgf, colour)]`` with the 1,536 features, ``PARTS`` side by side."""
        todo = sorted({j for j in jobs if j not in self.cache})
        if not todo:
            return
        if self._stored is not None:
            missing = [j for j in todo if job_key(*j) not in self._stored]
            if missing:
                raise ValueError(f"kg-lr: {len(missing)} games are not in {self.features}")
            for j in todo:
                self.cache[j] = self._stored[job_key(*j)]
            return
        out = np.zeros((len(todo), len(PARTS) * WIDTH))
        config = self.net().config
        args = [(s, c, self.maxply) for s, c in todo]
        # forkserver: forking a process that already runs CUDA threads can deadlock
        ctx = multiprocessing.get_context("forkserver")
        chunk: list[tuple[int, tuple]] = []
        npos = 0
        with ctx.Pool(self.processes, initializer=_init, initargs=(config,)) as pool:
            for gi, res in enumerate(pool.imap(own_positions, args, chunksize=8)):
                if res is not None:
                    chunk.append((gi, res))
                    npos += len(res[2])
                if npos >= self.flush:
                    self._read(chunk, out)
                    chunk, npos = [], 0
        if chunk:
            self._read(chunk, out)
        for gi, job in enumerate(todo):
            self.cache[job] = out[gi]

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], list[str], np.ndarray]]:
        from sklearn.linear_model import LogisticRegression
        from threadpoolctl import threadpool_limits

        self.embed([(g.sgf, g.color) for games in inp.candidates.values() for g in games]
                   + [(s, c) for qs in inp.questions.values() for q in qs
                      for s, c in zip(q.sgfs, q.colors)])
        out: dict[str, tuple[list[str], list[str], np.ndarray]] = {}
        for pool, games in inp.candidates.items():
            cands = sorted({g.player_id for g in games})
            col = {c: i for i, c in enumerate(cands)}
            ordered = sorted(games, key=lambda g: (col[g.player_id], g.game_id))
            y = np.array([col[g.player_id] for g in ordered])
            cols = self._cols
            x = np.stack([self.cache[(g.sgf, g.color)] for g in ordered])[:, cols]
            mu, sd = x.mean(axis=0), x.std(axis=0) + 1e-6
            qs = inp.questions[pool]
            with threadpool_limits(limits=self.threads):
                clf = LogisticRegression(C=self.C, max_iter=self.max_iter)
                clf.fit((x - mu) / sd, y)
                s = np.stack([clf.predict_log_proba(
                    (np.stack([self.cache[(a, c)] for a, c in zip(q.sgfs, q.colors)])[:, cols]
                     - mu) / sd
                ).sum(axis=0) for q in qs])
            if list(clf.classes_) != list(range(len(cands))):
                raise ValueError(f"kg-lr: classes out of order in pool {pool}")
            out[pool] = (cands, [q.question_id for q in qs], s)
        return out


def cache_main(argv=None) -> int:
    """``cache``: every candidate and question game of a test folder read once,
    saved as ``keys`` (``job_key``), ``x`` (float64) and ``settings`` (JSON), with the content
    digest beside it (``<out>.digest``)."""
    import argparse
    import time

    from aicup_go.bench.layout import candidates_file, player_test_file
    from aicup_go.common.repro import require_hash_seed, seed_everything
    from aicup_go.submit.formats import read_candidates, read_questions

    ap = argparse.ArgumentParser(prog="python -m aicup_go.player.kg_lr cache")
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--maxply", type=int, default=160, help="tests only; members default to 160")
    ap.add_argument("--split", type=int, default=60, help="tests only; members default to 60")
    a = ap.parse_args(argv)
    require_hash_seed()
    seed_everything(0, deterministic=True)
    d = Path(a.test_dir)
    jobs = set()
    for pool in ("pub", "priv"):
        jobs |= {(g.sgf, g.color) for g in read_candidates(d / candidates_file(pool))}
        jobs |= {(s, c) for q in read_questions(d / player_test_file(pool))
                 for s, c in zip(q.sgfs, q.colors)}
    t = time.time()
    m = KataGoPoolLR(processes=a.processes, batch=a.batch, device=a.device, maxply=a.maxply,
                     split=a.split)
    order = sorted(jobs)
    m.embed(order)
    keys = [job_key(*j) for j in order]
    if len(set(keys)) != len(keys):
        raise ValueError("kg-lr cache: two games share a key")
    x = np.stack([m.cache[j] for j in order]).astype(np.float64)
    settings = json.dumps(m.settings(), sort_keys=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, keys=np.array(keys), x=x, settings=np.array(settings))
    digest = content_digest(keys, x, settings)
    out.with_name(out.name + ".digest").write_text(digest + "\n", encoding="ascii")
    print(json.dumps({"games": len(keys), "seconds": round(time.time() - t), "digest": digest}))
    return 0


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2 or sys.argv[1] != "cache":
        raise SystemExit("usage: python -m aicup_go.player.kg_lr cache --test-dir <dir> --out <npz>")
    raise SystemExit(cache_main(sys.argv[2:]))
