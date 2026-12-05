"""Level members for `player`: how strong a player looks, read by the `rank` level network.

Every game goes through a ``fit-both`` level network (``rank.levelnet2``): the summed log
probability of the player's and the opponent's moves under each level. ``level-lr``: per pool a
logistic regression over the candidates on the level log posteriors (as ``tokseq-lr``);
``level-match``: log sum_L pi_q(L) pi_c(L), the chance that question and candidate share a level.
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Sequence

import numpy as np

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.common.runs import sha256_file

MODES = ("lr", "match")


def log_softmax(a: np.ndarray) -> np.ndarray:
    a = a - a.max(axis=-1, keepdims=True)
    return a - np.log(np.exp(a).sum(axis=-1, keepdims=True))


def game_features(sums: np.ndarray, w: float, t: float) -> np.ndarray:
    """``(games, 2, levels)`` sums -> ``(games, 2 * levels)``: the log posteriors of
    (own + w * opponent) / T and of own / T."""
    return np.concatenate([log_softmax((sums[:, 0] + w * sums[:, 1]) / t),
                           log_softmax(sums[:, 0] / t)], axis=1)


class LevelPoolMember:
    """Bench predictor (methods ``level-lr`` and ``level-match``). Inference runs in float32 and
    the BLAS threads are held at ``threads``, so a rerun gives the same bits."""

    task = "player"

    def __init__(self, checkpoint: str, mode: str = "lr", C: float = 10.0, max_iter: int = 500,
                 threads: int = 1, processes: int = 8, batch: int = 2048, chunk: int = 500
                 ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode: one of {MODES}, got {mode!r}")
        self.checkpoint, self.mode = str(checkpoint), mode
        self.C, self.max_iter, self.threads = float(C), int(max_iter), int(threads)
        self.processes, self.batch, self.chunk = int(processes), int(batch), int(chunk)
        self.name = f"level-{mode}"
        self.cache: dict[tuple[str, str], np.ndarray] = {}
        self._net = None

    def net(self):
        if self._net is None:
            from aicup_go.rank.levelnet2 import BothSidesRank
            self._net = BothSidesRank(self.checkpoint, batch=self.batch, processes=self.processes)
        return self._net

    def params(self) -> dict[str, object]:
        n = self.net()
        out: dict[str, object] = {"checkpoint": self.checkpoint,
                                  "checkpoint_sha256": sha256_file(self.checkpoint),
                                  "mode": self.mode, "w_opp": float(n.w_opp),
                                  "temperature": float(n.temperature), "chunk": self.chunk}
        if self.mode == "lr":
            out.update({"C": self.C, "max_iter": self.max_iter, "threads": self.threads})
        return out

    def embed(self, jobs: Sequence[tuple[str, str]]) -> None:
        """Fill ``cache[(sgf, colour)]`` with the ``(2, levels)`` sums (own, opponent). Games go
        through the network ``chunk`` at a time, their moves joined into one batch stream (the
        sorted order fixes the batches, so a rerun gives the same bits)."""
        from aicup_go.rank.levelnet2 import _job_sums, level_loglik

        n = self.net()
        todo = sorted({j for j in jobs if j not in self.cache})
        ctx = multiprocessing.get_context("forkserver")
        pool = ctx.Pool(self.processes) if self.processes > 1 else None
        try:
            for i in range(0, len(todo), self.chunk):
                part = todo[i:i + self.chunk]
                wins = (pool.map(_job_sums, part, chunksize=16) if pool is not None
                        else [_job_sums(j) for j in part])
                arr = np.zeros((len(part), 2, 10))
                for side in (0, 1):
                    ws = [w[side] for w in wins]
                    nz = [w for w in ws if len(w)]
                    if not nz:
                        continue
                    ll = level_loglik(n.model, np.concatenate(nz), n.device, self.batch)
                    k = 0
                    for j, w in enumerate(ws):
                        if len(w):
                            arr[j, side] = ll[k:k + len(w)].sum(axis=0)
                            k += len(w)
                for j, job in enumerate(part):
                    self.cache[job] = arr[j]
        finally:
            if pool is not None:
                pool.close()
                pool.join()

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], list[str], np.ndarray]]:
        from sklearn.linear_model import LogisticRegression
        from threadpoolctl import threadpool_limits

        self.embed([(g.sgf, g.color) for games in inp.candidates.values() for g in games]
                   + [(s, c) for qs in inp.questions.values() for q in qs
                      for s, c in zip(q.sgfs, q.colors)])
        n = self.net()
        w, t = float(n.w_opp), float(n.temperature)
        out: dict[str, tuple[list[str], list[str], np.ndarray]] = {}
        for pool, games in inp.candidates.items():
            cands = sorted({g.player_id for g in games})
            col = {c: i for i, c in enumerate(cands)}
            ordered = sorted(games, key=lambda g: (col[g.player_id], g.game_id))
            y = np.array([col[g.player_id] for g in ordered])
            cs = np.stack([self.cache[(g.sgf, g.color)] for g in ordered])
            qs = inp.questions[pool]
            qsums = [np.stack([self.cache[(s, c)] for s, c in zip(q.sgfs, q.colors)]) for q in qs]
            if self.mode == "match":
                g_c = cs[:, 0] + w * cs[:, 1]
                lc = np.zeros((len(cands), cs.shape[2]))
                np.add.at(lc, y, g_c)
                pc = np.exp(log_softmax(lc / t))
                pq = np.exp(log_softmax(np.stack(
                    [(qq[:, 0] + w * qq[:, 1]).sum(axis=0) for qq in qsums]) / t))
                s = np.log(pq @ pc.T + 1e-300)
            else:
                x = game_features(cs, w, t)
                mu, sd = x.mean(axis=0), x.std(axis=0) + 1e-9
                with threadpool_limits(limits=self.threads):
                    clf = LogisticRegression(C=self.C, max_iter=self.max_iter)
                    clf.fit((x - mu) / sd, y)
                    s = np.stack([clf.predict_log_proba(
                        (game_features(qq, w, t) - mu) / sd).sum(axis=0) for qq in qsums])
                if list(clf.classes_) != list(range(len(cands))):
                    raise ValueError(f"level-lr: classes out of order in pool {pool}")
            out[pool] = (cands, [q.question_id for q in qs], s)
        return out
