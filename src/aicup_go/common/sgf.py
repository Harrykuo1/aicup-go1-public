"""Minimal SGF (FF[4]) parser for Go game records.

Only the main line of the game tree is kept. Points are flat indices ``y * size + x`` where
``x`` is the column and ``y`` the row, both counted from the top-left corner as in SGF
coordinates (``"pd"`` -> x=15, y=3). A pass is ``None``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

COLORS = ("B", "W")
SETUP_PROPS = ("AB", "AW", "AE")

_TOKEN = re.compile(r"\s*(?:(\()|(\))|(;)|([A-Z]+)((?:\s*\[(?:[^\]\\]|\\.)*\])+))", re.DOTALL)
_VALUE = re.compile(r"\[((?:[^\]\\]|\\.)*)\]", re.DOTALL)
_ESCAPE = re.compile(r"\\(\r\n|\n\r|\n|\r|.)", re.DOTALL)
_LINE_BREAKS = ("\n", "\r", "\r\n", "\n\r")


class SGFError(ValueError):
    """The SGF text is malformed or uses a construct this parser does not support."""


@dataclass(frozen=True)
class Game:
    size: int
    moves: tuple[tuple[str, int | None], ...]
    # Root setup stones by property (AB, AW, AE).
    setup: dict[str, tuple[int, ...]] = field(default_factory=dict)
    # Other root properties (everything except SZ, setup and moves).
    props: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # Identifiers of non-move properties seen in later nodes (e.g. comments).
    node_props: frozenset[str] = frozenset()


def _unescape(value: str) -> str:
    # A backslash before a line break is a soft break; before any other char it escapes it.
    return _ESCAPE.sub(lambda m: "" if m.group(1) in _LINE_BREAKS else m.group(1), value)


def _main_line(text: str) -> list[dict[str, list[str]]]:
    """Return the nodes of the first game tree, following the first variation at each fork."""
    pos = 0
    depth = 0
    skip_depth = 0  # > 0 while inside a non-first variation
    child_taken: list[bool] = []  # per open level: has its first variation been entered
    nodes: list[dict[str, list[str]]] = []
    node: dict[str, list[str]] | None = None
    finished = False
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if m is None:
            if not text[pos:].strip():
                break
            raise SGFError(f"unexpected text at offset {pos}: {text[pos:pos + 20]!r}")
        pos = m.end()
        open_, close, semi, ident, values = m.groups()
        if finished:
            raise SGFError("content after the end of the first game tree")
        if open_:
            node = None
            if skip_depth:
                skip_depth += 1
            elif depth == 0:
                depth = 1
                child_taken = [False]
            elif child_taken[-1]:
                skip_depth = 1
            else:
                child_taken[-1] = True
                depth += 1
                child_taken.append(False)
        elif close:
            node = None
            if skip_depth:
                skip_depth -= 1
            elif depth == 0:
                raise SGFError("unbalanced ')'")
            else:
                depth -= 1
                child_taken.pop()
                finished = depth == 0
        elif semi:
            if depth == 0:
                raise SGFError("node outside a game tree")
            if not skip_depth:
                node = {}
                nodes.append(node)
        elif not skip_depth:
            if node is None:
                raise SGFError(f"property {ident} outside a node")
            if ident in node:
                raise SGFError(f"duplicate property {ident} in one node")
            node[ident] = [_unescape(v) for v in _VALUE.findall(values)]
    if depth != 0 or skip_depth:
        raise SGFError("unterminated game tree")
    if not nodes:
        raise SGFError("empty game tree")
    return nodes


def _point(value: str, size: int) -> int:
    if len(value) != 2:
        raise SGFError(f"bad point {value!r}")
    x = ord(value[0]) - 97
    y = ord(value[1]) - 97
    if not (0 <= x < size and 0 <= y < size):
        raise SGFError(f"point {value!r} outside a {size}x{size} board")
    return y * size + x


def _move_point(value: str, size: int) -> int | None:
    if value == "" or (value == "tt" and size <= 19):
        return None
    return _point(value, size)


def _board_size(root: dict[str, list[str]]) -> int:
    values = root.get("SZ", ["19"])
    if len(values) != 1 or ":" in values[0]:
        raise SGFError(f"unsupported SZ {values!r}")
    try:
        size = int(values[0])
    except ValueError as exc:
        raise SGFError(f"bad SZ {values[0]!r}") from exc
    if not 1 <= size <= 25:
        raise SGFError(f"unsupported board size {size}")
    return size


def parse_sgf(text: str) -> Game:
    """Parse one SGF game record and return its main line."""
    nodes = _main_line(text)
    size = _board_size(nodes[0])
    setup: dict[str, tuple[int, ...]] = {}
    props: dict[str, tuple[str, ...]] = {}
    node_props: set[str] = set()
    moves: list[tuple[str, int | None]] = []
    for index, node in enumerate(nodes):
        colors = [c for c in COLORS if c in node]
        if len(colors) > 1:
            raise SGFError("node with both B and W")
        for ident, values in node.items():
            if ident in COLORS:
                if len(values) != 1:
                    raise SGFError(f"move property {ident} with {len(values)} values")
                moves.append((ident, _move_point(values[0], size)))
            elif ident in SETUP_PROPS:
                if index != 0:
                    raise SGFError(f"setup property {ident} after the root node")
                setup[ident] = tuple(_point(v, size) for v in values)
            elif index == 0:
                if ident != "SZ":
                    props[ident] = tuple(values)
            else:
                node_props.add(ident)
    return Game(size=size, moves=tuple(moves), setup=setup, props=props,
                node_props=frozenset(node_props))


def point_to_sgf(point: int | None, size: int = 19) -> str:
    """Inverse of the move coordinate mapping; a pass becomes an empty string."""
    if point is None:
        return ""
    y, x = divmod(point, size)
    return chr(97 + x) + chr(97 + y)
