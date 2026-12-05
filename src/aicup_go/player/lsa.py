"""Local shapes compared through latent topics learned from who plays them together.

A players x shapes tf-idf matrix of training players' 5x5 shape counts (the ``profiles`` file) is
reduced by truncated SVD (latent semantic analysis, Deerwester et al. 1990; ``rank=0``: no
topics); a candidate's and a query's tf-idf profiles are projected onto the topics and compared
by cosine. The method sees one pool at a time.
"""

from __future__ import annotations

import numpy as np

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.common.runs import sha256_file
from aicup_go.player.shapes import LocalShapePlayer


class LsaShapePlayer:
    task = "player"

    def __init__(self, profiles: str = "runs/A0072_style_neighbours/profiles.npz",
                 rank: int = 128, processes: int | None = None) -> None:
        self.profiles, self.rank = profiles, int(rank)
        z = np.load(profiles)
        self.vocab = z["vocab"]
        x = (z["a"] + z["b"]).astype(np.float64)
        self.idf = np.log(len(x) / (1.0 + (x > 0).sum(0)))
        t = np.log1p(x) * self.idf
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
        if self.rank > 0:
            _, s, vt = np.linalg.svd(t, full_matrices=False)
            self.topics = vt[:self.rank].T  # (shapes, rank)
            self.singular = s[:self.rank]
        else:  # the control: the same tf-idf profiles compared shape by shape (no topics)
            self.topics = np.eye(len(self.vocab))
            self.singular = np.zeros(0)
        self.tok = LocalShapePlayer(sizes=(5,), edge=False, processes=processes)
        self.name = "lsa-shapes"

    def params(self) -> dict[str, object]:
        return {"profiles": self.profiles, "profiles_sha256": sha256_file(self.profiles),
                "rank": self.rank, "explained": round(float((self.singular ** 2).sum()), 4)}

    def fit(self, corpus, mask) -> None:  # nothing is trained on the corpus
        return None

    def _vectors(self, groups: list[list[tuple[str, str]]]) -> np.ndarray:
        """One unit vector per group of games, tokenised together (parallel when large)."""
        flat = [g for grp in groups for g in grp]
        toks = self.tok._tokens(flat)
        out, pos = [], 0
        for grp in groups:
            counts = np.zeros(len(self.vocab))
            for t in toks[pos:pos + len(grp)]:
                w = t[5]
                idx = np.minimum(np.searchsorted(self.vocab, w), len(self.vocab) - 1)
                idx = idx[self.vocab[idx] == w]
                counts += np.bincount(idx, minlength=len(self.vocab))
            pos += len(grp)
            v = (np.log1p(counts) * self.idf) @ self.topics
            out.append(v / max(np.linalg.norm(v), 1e-12))
        return np.stack(out)

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], list[str], np.ndarray]]:
        out = {}
        for pool, games in inp.candidates.items():
            cands = sorted({g.player_id for g in games})
            by_c: dict[str, list[tuple[str, str]]] = {c: [] for c in cands}
            for g in games:
                by_c[g.player_id].append((g.sgf, g.color))
            cv = self._vectors([by_c[c] for c in cands])
            qs = inp.questions[pool]
            qv = self._vectors([list(zip(q.sgfs, q.colors)) for q in qs])
            out[pool] = (cands, [q.question_id for q in qs], qv @ cv.T)
        return out
