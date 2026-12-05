"""Playstyle BC Similarity (Lin, Chiu, Wu, TMLR 2024, eq. 5) between questions and candidates.

The similarity of question Q and candidate C is the sum over states both visited of the
Bhattacharyya coefficient BC(pi_Q(s), pi_C(s)) of their action distributions, divided by the
number of states either visited; states (``common.local``: the whole board, or the 5x5 / 3x3
window around the opponent's previous move) of all scales are counted together.
"""

from __future__ import annotations

import numpy as np

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.common.local import local_features
from aicup_go.common.moves import ORIENTATIONS

SCALES = ("fine", "mid", "coarse")
ACTIONS = 400  # >= every action code (points 0-361, offsets 0-82)
CHUNK = 20_000


def _state_action(feat: dict[str, np.ndarray], scale: str) -> tuple[np.ndarray, np.ndarray]:
    if scale == "fine":
        return feat["fine"], feat["point"].astype(np.int64)
    return (feat[scale] * 16 + feat["bucket"].astype(np.int64)), feat["offset"].astype(np.int64)


def _sqrt_dist(owner: np.ndarray, state: np.ndarray, key: np.ndarray, n_owner: int
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unique (owner, key) pairs and sqrt(n(owner, state, action) / n(owner, state))."""
    pair, n_sa = np.unique(key * n_owner + owner, return_counts=True)
    k, o = np.divmod(pair, n_owner)
    s = k // ACTIONS
    sp, n_s = np.unique(state * n_owner + owner, return_counts=True)
    denom = n_s[np.searchsorted(sp, s * n_owner + o)]
    return o, k, np.sqrt(n_sa / denom)


def _dense_dot(q_owner, q_key, q_val, c_owner, c_key, c_val, n_q: int, n_c: int) -> np.ndarray:
    """(n_q x n_c) sum over shared keys of q_val * c_val. Keys are compact ids; each
    (owner, key) pair appears at most once per side."""
    out = np.zeros((n_q, n_c))
    qo, co = np.argsort(q_key, kind="stable"), np.argsort(c_key, kind="stable")
    q_owner, q_key, q_val = q_owner[qo], q_key[qo], q_val[qo]
    c_owner, c_key, c_val = c_owner[co], c_key[co], c_val[co]
    n_keys = int(max(q_key.max(initial=-1), c_key.max(initial=-1))) + 1
    for lo in range(0, n_keys, CHUNK):
        hi = min(lo + CHUNK, n_keys)
        qa, qb = np.searchsorted(q_key, [lo, hi])
        ca, cb = np.searchsorted(c_key, [lo, hi])
        if qa == qb or ca == cb:
            continue
        u = np.zeros((n_q, hi - lo), dtype=np.float32)
        v = np.zeros((hi - lo, n_c), dtype=np.float32)
        u[q_owner[qa:qb], q_key[qa:qb] - lo] = q_val[qa:qb]
        v[c_key[ca:cb] - lo, c_owner[ca:cb]] = c_val[ca:cb]
        out += u @ v
    return out


class StateStylePlayer:
    task = "player"

    def __init__(self, scales: tuple[str, ...] | list[str] = SCALES, skip_first: int = 0,
                 max_ply: int | None = None, orient: str = "raw",
                 shuffle_refs: bool = False) -> None:
        if not scales or set(scales) - set(SCALES):
            raise ValueError(f"scales must be a subset of {SCALES}")
        if orient not in ORIENTATIONS:
            raise ValueError(f"orient must be one of {ORIENTATIONS}")
        self.scales = tuple(scales)
        self.skip_first = skip_first
        self.max_ply = max_ply
        self.orient = orient
        self.shuffle_refs = shuffle_refs
        self.name = "pc"

    def params(self) -> dict[str, object]:
        return {"scales": list(self.scales), "skip_first": self.skip_first,
                "max_ply": self.max_ply, "orient": self.orient,
                "shuffle_refs": self.shuffle_refs}

    def fit(self, corpus, mask) -> None:  # nothing is trained
        return None

    def _features(self, games):
        return local_features(games, self.orient, self.skip_first, self.max_ply)

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], list[str], np.ndarray]]:
        out = {}
        for pool, games in inp.candidates.items():
            cands = sorted({g.player_id for g in games})
            col = {c: i for i, c in enumerate(cands)}
            owner = np.array([col[g.player_id] for g in games])
            if self.shuffle_refs:  # negative control: break the link between games and people
                owner = np.random.default_rng(0).permutation(owner)
            qs = inp.questions[pool]
            q_game_owner = np.repeat(np.arange(len(qs)), [len(q.sgfs) for q in qs])
            cf = self._features([(g.sgf, g.color) for g in games])
            qf = self._features([(s, c) for q in qs for s, c in zip(q.sgfs, q.colors)])
            c_own, q_own = owner[cf["game"]], q_game_owner[qf["game"]]
            out[pool] = (cands, [q.question_id for q in qs],
                         self.similarity(cf, c_own, qf, q_own, len(cands), len(qs)))
        return out

    def similarity(self, cf, c_own, qf, q_own, n_c: int, n_q: int) -> np.ndarray:
        """(questions x candidates) Playstyle BC Similarity over all scales."""
        num = np.zeros((n_q, n_c))
        inter = np.zeros((n_q, n_c))
        n_states_q = np.zeros(n_q)
        n_states_c = np.zeros(n_c)
        for scale in self.scales:
            cs, ca = _state_action(cf, scale)
            qst, qa = _state_action(qf, scale)
            # compact state ids shared by both sides; candidate rows whose state no question
            # visited only count toward the candidate's number of states
            _, inv = np.unique(np.concatenate([qst, cs]), return_inverse=True)
            q_sid, c_sid = inv[:len(qst)], inv[len(qst):]
            for sid, own, n, tot in ((q_sid, q_own, n_q, n_states_q),
                                     (c_sid, c_own, n_c, n_states_c)):
                tot += np.bincount(np.unique(sid * n + own) % n, minlength=n)
            # keep only states some question visited, renumbered 0..k-1
            q_states = np.unique(q_sid)
            keep = np.isin(c_sid, q_states)
            c_sid = np.searchsorted(q_states, c_sid[keep])
            q_sid = np.searchsorted(q_states, q_sid)
            c_act, c_own_k = ca[keep], c_own[keep]
            q_key, c_key = q_sid * ACTIONS + qa, c_sid * ACTIONS + c_act
            qo, qk, qv = _sqrt_dist(q_own, q_sid, q_key, n_q)
            co, ck, cv = _sqrt_dist(c_own_k, c_sid, c_key, n_c)
            _, kinv = np.unique(np.concatenate([qk, ck]), return_inverse=True)
            num += _dense_dot(qo, kinv[:len(qk)], qv, co, kinv[len(qk):], cv, n_q, n_c)
            qs_pair = np.unique(q_sid * n_q + q_own)
            cs_pair = np.unique(c_sid * n_c + c_own_k)
            qsid, qso = np.divmod(qs_pair, n_q)
            csid, cso = np.divmod(cs_pair, n_c)
            inter += _dense_dot(qso, qsid, np.ones(len(qso)), cso, csid, np.ones(len(cso)),
                                n_q, n_c)
        union = n_states_q[:, None] + n_states_c[None, :] - inter
        return np.divide(num, union, out=np.zeros_like(num), where=union > 0)
