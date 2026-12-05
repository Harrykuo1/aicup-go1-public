"""Sparse counts of ids per owner (candidate, question or level), looked up as dense rows.

Used by the counting baselines: ``build`` counts (id, owner) pairs once, ``lookup`` returns,
for a batch of ids, a dense (ids x owners) count matrix and the total over owners.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CountTable:
    """Counts of ids per candidate, one sparse row per id."""

    ids: np.ndarray
    indptr: np.ndarray
    cand: np.ndarray
    count: np.ndarray
    total: np.ndarray
    n_cand: int

    @classmethod
    def build(cls, ids: np.ndarray, cands: np.ndarray, n_cand: int) -> CountTable:
        pair, cnt = np.unique(ids * n_cand + cands, return_counts=True)
        key, cand = np.divmod(pair, n_cand)
        uniq, start = np.unique(key, return_index=True)
        count = cnt.astype(np.float64)
        total = np.add.reduceat(count, start) if len(start) else np.zeros(0)
        return cls(uniq, np.append(start, len(key)), cand, count, total, n_cand)

    def lookup(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(per-candidate counts (len(q), n_cand), pool totals (len(q),))`` of ids ``q``."""
        dense = np.zeros((len(q), self.n_cand))
        tot = np.zeros(len(q))
        if not len(self.ids) or not len(q):
            return dense, tot
        r = np.minimum(np.searchsorted(self.ids, q), len(self.ids) - 1)
        rows = np.flatnonzero(self.ids[r] == q)
        rr = r[rows]
        lo = self.indptr[rr]
        length = self.indptr[rr + 1] - lo
        rep = np.repeat(rows, length)
        off = (np.arange(length.sum()) - np.repeat(np.cumsum(length) - length, length)
               + np.repeat(lo, length))
        dense[rep, self.cand[off]] = self.count[off]
        tot[rows] = self.total[rr]
        return dense, tot
