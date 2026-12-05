"""Skip-gram order tokens, counted (aicup_go.player.orderpairs)."""

from __future__ import annotations

import random

import numpy as np

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.player.orderpairs import OrderPairPlayer, ResponsePairPlayer, pair_tokens
from aicup_go.submit.formats import CandidateGame, Question


def sgf_of(points: list[int]) -> str:
    moves = "".join(f";{'BW'[i % 2]}[{chr(97 + p % 19)}{chr(97 + p // 19)}]"
                    for i, p in enumerate(points))
    return f"(;SZ[19]{moves})"


def pool(seed: int = 0, n_cand: int = 6, refs: int = 4) -> EpisodeInput:
    """As tests/test_player_shapes.py: question i repeats a reference game of candidate i."""
    rng = random.Random(seed)
    games = {c: [rng.sample(range(361), 80) for _ in range(refs)] for c in range(n_cand)}
    cands = [CandidateGame(f"pub_g_{c * refs + j:06d}", f"pub_p_{c:04d}", sgf_of(g), "B")
             for c, gs in games.items() for j, g in enumerate(gs)]
    qs = [Question(f"pub_q_{c:04d}", (sgf_of(games[c][0]),), ("B",)) for c in range(n_cand)]
    return EpisodeInput({"pub": qs}, {"pub": cands})


def test_pair_tokens_encode_order_and_gap():
    t = np.array([5, 7, 9], dtype=np.int64)
    one = pair_tokens(t, (1,))
    assert len(one) == 2 and len(set(one.tolist())) == 2
    rev = pair_tokens(t[::-1].copy(), (1,))
    assert set(one.tolist()).isdisjoint(rev.tolist())  # (5, 7) is not (7, 5)
    both = pair_tokens(t, (1, 2))
    assert len(both) == 3
    assert len(pair_tokens(np.array([1], dtype=np.int64), (1, 2))) == 0


def test_a_copied_game_points_to_its_owner_and_the_shuffle_keeps_the_bag():
    inp = pool()
    _, _, s = OrderPairPlayer(sizes=(3,)).predict(inp)["pub"]
    assert np.array_equal(s.argmax(axis=1), np.arange(len(s)))
    m = OrderPairPlayer(sizes=(3,), shuffle=True)
    toks = m._tokens([(g.sgf, g.color) for g in inp.candidates["pub"][:1]])[0][3]
    plain = OrderPairPlayer(sizes=(3,))._tokens([(g.sgf, g.color)
                                                 for g in inp.candidates["pub"][:1]])[0][3]
    assert len(toks) == len(plain) and not np.array_equal(np.sort(toks), np.sort(plain))


def test_response_words_find_the_owner_and_the_shuffle_keeps_the_count():
    inp = pool()
    _, _, s = ResponsePairPlayer(sizes=(3,)).predict(inp)["pub"]
    assert np.array_equal(s.argmax(axis=1), np.arange(len(s)))
    games = [(g.sgf, g.color) for g in inp.candidates["pub"][:1]]
    plain = ResponsePairPlayer(sizes=(3,))._tokens(games)[0][3]
    mixed = ResponsePairPlayer(sizes=(3,), shuffle=True)._tokens(games)[0][3]
    assert len(plain) == len(mixed) and not np.array_equal(np.sort(plain), np.sort(mixed))


def test_geo_pairs_without_geometry_are_the_order_words():
    from aicup_go.player.orderpairs import GeoPairPlayer

    games = [(sgf_of(random.Random(s).sample(range(361), 60)), "B") for s in range(3)]
    plain = OrderPairPlayer(sizes=(3, 5), gaps=(1, 2), processes=1)._tokens(games)
    geo0 = GeoPairPlayer(sizes=(3, 5), gaps=(1, 2), geo=False, processes=1)._tokens(games)
    for a, b in zip(plain, geo0):
        for k in (3, 5):
            np.testing.assert_array_equal(np.sort(a[k]), np.sort(b[k]))
    geo = GeoPairPlayer(sizes=(3,), gaps=(1,), geo=True, processes=1)._tokens(games)
    assert all(len(g[3]) == len(p[3][: len(g[3])]) for g, p in zip(geo, plain))


def test_geo_bucket_follows_the_distance():
    from aicup_go.player.orderpairs import GEO_EDGES, GeoPairPlayer

    d = np.array([0, 1, 2, 3, 4, 6, 7, 10, 11, 18])
    assert np.searchsorted(GEO_EDGES, d, side="right").tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    games = [(sgf_of(random.Random(s).sample(range(361), 60)), "B") for s in range(4)]
    plain = GeoPairPlayer(sizes=(3,), gaps=(1, 2), geo=False, processes=1)._tokens(games)
    geo = GeoPairPlayer(sizes=(3,), gaps=(1, 2), geo=True, processes=1)._tokens(games)
    pw = np.concatenate([g[3] for g in plain])
    gw = np.concatenate([g[3] for g in geo])
    assert len(pw) == len(gw)
    # every geometry word refines exactly one plain word
    pairs = {}
    for a, b in zip(gw.tolist(), pw.tolist()):
        assert pairs.setdefault(a, b) == b
    assert len(set(gw.tolist())) >= len(set(pw.tolist()))


def test_triples_are_unordered_and_play_in_a_pool():
    from aicup_go.player.orderpairs import TriplePlayer

    m = TriplePlayer(sizes=(3, 5), processes=1)
    games = [(sgf_of(random.Random(s).sample(range(361), 40)), "B") for s in range(2)]
    toks = m._tokens(games)
    n_own = 20
    assert all(len(t[3]) == n_own - 2 for t in toks)
    out = TriplePlayer(sizes=(3, 5), processes=1).predict(pool())["pub"]
    assert np.argmax(out[2], axis=1).tolist() == list(range(6))
