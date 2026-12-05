"""Per-move token tables (``aicup_go.common.movetokens``)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from aicup_go.common import movetokens as mt
from aicup_go.common.moves import game_points
from aicup_go.common.shapes import game_shapes
from aicup_go.player import events, rhythm

FIXTURE = Path(__file__).parent / "fixtures" / "sample_train_A.csv"


def fixture_rows():
    with open(FIXTURE, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_rows_are_the_own_moves_with_every_field_aligned_by_ply():
    for r in fixture_rows()[:6]:
        for color in ("B", "W"):
            sgf = r["sgf_content"]
            ply, ids, hashes = mt.raw_table(sgf, color, False)
            s = game_shapes(sgf, color)
            assert np.array_equal(ply, s["ply"])
            for f in mt.SHAPE_FIELDS:
                assert np.array_equal(hashes[f], s[f])
            at = {int(p): i for i, p in enumerate(ply)}
            moves, _ = rhythm.move_tokens(sgf, color)
            assert moves and all(t in at for t, *_ in moves)
            for t, i_tok, r_tok, t_tok, _ in moves:
                row = ids[at[t]]
                assert row[mt.COL["I"]] == 2 + rhythm.TOK[i_tok]
                assert row[mt.COL["R"]] == 2 + rhythm.TOK[r_tok]
                assert row[mt.COL["T"]] == 2 + rhythm.TOK[t_tok]
            colors, points = game_points(sgf)
            evs = events.extract_events(colors, points, 0 if color == "B" else 1)
            seen = {(int(p), f) for p in ply for f in ("event", "resp")
                    if ids[at[int(p)], mt.COL[f]] != mt.NONE}
            assert len(seen) == len(evs)
            for t, tok in evs:
                f = "resp" if tok.startswith("RESP:") else "event"
                assert ids[at[t], mt.COL[f]] == 2 + events.TOK[tok]
            assert np.array_equal(ids[:, mt.COL["edge"]], 2 + s["edge"])
            assert np.array_equal(ids[:, mt.COL["phase"]],
                                  2 + np.minimum(ply // mt.PHASE_PLIES, mt.PHASES - 1))
            assert np.array_equal(ids[:, mt.COL["point"]], 2 + s["point"])
            assert np.all(ids[:, mt.COL["side"]] == 2)
            assert np.all(ids[:, [mt.COL[f] for f in mt.SHAPE_FIELDS]] == mt.NONE)


def test_opponent_rows_interleave_by_ply():
    sgf = fixture_rows()[0]["sgf_content"]
    ply, ids, _ = mt.raw_table(sgf, "B", True)
    own_ply, own_ids, _ = mt.raw_table(sgf, "B", False)
    opp_ply, opp_ids, _ = mt.raw_table(sgf, "W", False)
    assert np.all(np.diff(ply) > 0) and len(ply) == len(own_ply) + len(opp_ply)
    own = ids[:, mt.COL["side"]] == 2
    assert np.array_equal(ply[own], own_ply) and np.array_equal(ids[own], own_ids)
    other = opp_ids.copy()
    other[:, mt.COL["side"]] = 3
    assert np.array_equal(ply[~own], opp_ply) and np.array_equal(ids[~own], other)


def test_vocabulary_keeps_frequent_shapes_and_maps_the_rest_to_none():
    rows = fixture_rows()
    hashes = [mt.raw_table(r["sgf_content"], r["color"], False)[2] for r in rows]
    vocab = mt.build_vocab(hashes, min_count=3, cap=50)
    for f in mt.SHAPE_FIELDS:
        allh = np.concatenate([h[f] for h in hashes])
        keys, counts = np.unique(allh, return_counts=True)
        freq = dict(zip(keys.tolist(), counts.tolist()))
        assert len(vocab[f]) == min(50, int((counts >= 3).sum()))
        c = [freq[h] for h in vocab[f].tolist()]
        assert c == sorted(c, reverse=True) and min(c) >= 3
    enc = mt.Encoder(vocab)
    _, ids = enc.table(rows[0]["sgf_content"], rows[0]["color"], False)
    raw = hashes[0]
    assert ids.dtype == np.uint16
    for f in mt.SHAPE_FIELDS:
        rank = {h: i + 2 for i, h in enumerate(vocab[f].tolist())}
        want = [rank.get(h, mt.NONE) for h in raw[f].tolist()]
        assert ids[:, mt.COL[f]].tolist() == want
    sizes = mt.sizes_of(vocab)
    for f in mt.FIELDS:
        assert ids[:, mt.COL[f]].max() < sizes[f]


def test_tables_in_processes_match_one_process():
    rows = fixture_rows()[:8]
    games = [(r["sgf_content"], r["color"]) for r in rows]
    vocab = mt.build_vocab(mt.shape_hashes(games, True, 1), 2, 1000)
    a = list(mt.tables(games, vocab, True, 1))
    b = list(mt.tables(games, vocab, True, 2))
    for (pa, ia), (pb, ib) in zip(a, b, strict=True):
        assert np.array_equal(pa, pb) and np.array_equal(ia, ib)


def test_field_groups():
    assert mt.fields_of("shapes", False) == mt.SHAPE_FIELDS
    assert mt.fields_of("rhythm,pos", True) == ("I", "R", "T", "edge", "phase", "side")
    assert mt.fields_of("pos,abs", False) == ("edge", "phase", "point")
    try:
        mt.fields_of("shapes,bogus", False)
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown group must fail")
