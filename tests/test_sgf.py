import pytest

from aicup_go.common.sgf import SGFError, parse_sgf, point_to_sgf


def test_basic_record():
    game = parse_sgf("(;SZ[19];B[pd];W[dp];B[])")
    assert game.size == 19
    assert game.moves == (("B", 3 * 19 + 15), ("W", 15 * 19 + 3), ("B", None))
    assert game.setup == {}
    assert game.props == {}
    assert game.node_props == frozenset()


def test_tt_is_a_pass_on_19x19():
    game = parse_sgf("(;SZ[19];B[tt];W[aa])")
    assert game.moves == (("B", None), ("W", 0))


def test_default_size_and_root_props():
    game = parse_sgf("(;KM[6.5]HA[2]AB[dd][pp];W[aa])")
    assert game.size == 19
    assert game.props == {"KM": ("6.5",), "HA": ("2",)}
    assert game.setup == {"AB": (3 * 19 + 3, 15 * 19 + 15)}
    assert game.moves == (("W", 0),)


def test_main_line_follows_first_variation():
    game = parse_sgf("(;SZ[9];B[aa](;W[bb];B[cc])(;W[dd]))")
    assert [p for _, p in game.moves] == [0, 10, 20]


def test_nested_variations_are_skipped():
    game = parse_sgf("(;SZ[9];B[aa](;W[bb](;B[cc])(;B[ee]))(;W[dd](;B[ff])))")
    assert [p for _, p in game.moves] == [0, 10, 20]


def test_escapes_and_node_props():
    game = parse_sgf("(;SZ[9]C[a \\] b];B[aa]C[note\\\\];W[bb])")
    assert game.props == {"C": ("a ] b",)}
    assert game.node_props == frozenset({"C"})
    assert len(game.moves) == 2


def test_whitespace_is_ignored():
    game = parse_sgf(" ( ;SZ[9]\n;B[aa] ;W[bb] ) \n")
    assert len(game.moves) == 2


@pytest.mark.parametrize(
    "text",
    [
        "(;SZ[9];B[jj])",  # outside a 9x9 board
        "(;SZ[19];B[p])",  # malformed point
        "(;SZ[19];B[aa]W[bb])",  # two moves in one node
        "(;SZ[19];B[aa]",  # unterminated
        "(;SZ[19];B[aa]))",  # unbalanced
        "(;SZ[19];B[aa])(;SZ[19];B[bb])",  # second game tree
        "(;SZ[19];B[aa];AB[bb])",  # setup after the root
        "(;SZ[x];B[aa])",  # bad size
        ";B[aa]",  # no game tree
        "(;SZ[19];B[aa][bb])",  # move with two values
        "(;SZ[19];b[aa])",  # lowercase identifier
    ],
)
def test_errors(text):
    with pytest.raises(SGFError):
        parse_sgf(text)


def test_point_to_sgf_roundtrip():
    for point in (0, 18, 3 * 19 + 15, 360):
        game = parse_sgf(f"(;SZ[19];B[{point_to_sgf(point)}])")
        assert game.moves == (("B", point),)
    assert point_to_sgf(None) == ""
