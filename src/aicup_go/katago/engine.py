"""The raw network judgement of every position of a game, from ``katago analysis``.

One visit per position (no search): the network's first impression, under Japanese rules with
komi 6.5 (the SGFs carry neither). Per position (turn t is the position before move t): Black's
win rate and lead, the network's uncertainty, the policy probability and rank of the move played,
the policy's first choice and its probability, and the policy entropy (``FIELDS``).
"""

from __future__ import annotations

import json
import subprocess
import threading
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

import numpy as np

from aicup_go.common.moves import PASS, game_points

RULES = "japanese"
KOMI = 6.5
COLUMNS = "ABCDEFGHJKLMNOPQRST"  # GTP skips the letter I
# Per position: winrate, lead (Black's win probability and score lead); score_stdev, st_wr_err,
# st_score_err (the network's own uncertainty; the last two only for recent networks, else
# negative); p_move, move_rank (the policy probability of the move played next and how many moves
# the policy prefers to it; NaN / -1 after the last move); p_top, top_move (the policy's first
# choice and its probability, 361 a pass); entropy (of the policy, in nats).
FIELDS = {
    "winrate": np.float32, "lead": np.float32, "score_stdev": np.float32,
    "st_wr_err": np.float32, "st_score_err": np.float32, "p_move": np.float32,
    "move_rank": np.int16, "p_top": np.float32, "top_move": np.int16, "entropy": np.float32,
}


def gtp_move(point: int) -> str:
    if point == PASS:
        return "pass"
    y, x = divmod(point, 19)
    return f"{COLUMNS[x]}{19 - y}"


def query(qid: str, colors: np.ndarray, points: np.ndarray, komi: float = KOMI,
          history: bool = False) -> dict[str, object]:
    """One game's analysis request. ``history`` lets the network see the moves before each
    position (KataGo's analysis ignores them by default)."""
    moves = [["W" if c else "B", gtp_move(int(p))] for c, p in zip(colors, points)]
    out: dict[str, object] = {
        "id": qid, "moves": moves, "rules": RULES, "komi": komi, "boardXSize": 19,
        "boardYSize": 19, "analyzeTurns": list(range(len(moves) + 1)), "maxVisits": 1,
        "includePolicy": True}
    if history:
        out["overrideSettings"] = {"ignorePreRootHistory": False}
    return out


def position_row(resp: Mapping, next_point: int | None) -> tuple:
    """One position's numbers, in the order of ``FIELDS``."""
    info = resp["rootInfo"]
    p = np.asarray(resp["policy"], dtype=np.float64)
    p = np.where(p >= 0, p, 0.0)  # illegal moves are reported as -1
    top = int(np.argmax(p))
    nz = p[p > 0]
    entropy = float(-(nz * np.log(nz)).sum())
    if next_point is None:
        p_move, rank = float("nan"), -1
    else:
        p_move = float(p[next_point])
        rank = int((p > p_move).sum())
    return (info["rawWinrate"], info["rawLead"], info["rawScoreSelfplayStdev"],
            info["rawStWrError"], info["rawStScoreError"], p_move, rank, float(p[top]), top,
            entropy)


@dataclass
class _Game:
    key: str
    points: np.ndarray
    rows: list = field(default_factory=list)
    left: int = 0


class Collector:
    """Turns engine responses (one per position, in any order) into finished games. A game the
    engine rejects, or whose response cannot be read, is finished as failed and the rest of its
    responses are ignored, so one bad game never stops a long run."""

    def __init__(self) -> None:
        self.games: dict[str, _Game] = {}
        self.dropped: set[str] = set()
        self.warnings: list[str] = []

    def add(self, qid: str, key: str, points: np.ndarray) -> None:
        n = len(points) + 1
        self.games[qid] = _Game(key, points, [None] * n, n)

    def _fail(self, qid: str, error: str) -> tuple[str, None, str]:
        self.dropped.add(qid)
        return self.games.pop(qid).key, None, error

    def take(self, resp: Mapping) -> tuple[str, dict[str, np.ndarray] | None, str] | None:
        """``(key, arrays, error)`` when ``resp`` finishes a game, else None."""
        qid = str(resp.get("id"))
        if "warning" in resp:
            self.warnings.append(f"{qid}: {resp['warning']}")
            return None
        if qid in self.dropped:
            return None
        g = self.games.get(qid)
        if g is None:
            raise RuntimeError(f"response for an unknown query: {str(resp)[:200]}")
        if "error" in resp:
            return self._fail(qid, str(resp["error"]))
        try:
            t = int(resp["turnNumber"])
            if g.rows[t] is not None:
                raise ValueError(f"turn {t} answered twice")
            g.rows[t] = position_row(resp, int(g.points[t]) if t < len(g.points) else None)
        except (KeyError, IndexError, TypeError, ValueError) as e:
            return self._fail(qid, f"unreadable response: {e!r}")
        g.left -= 1
        if g.left:
            return None
        del self.games[qid]
        cols = list(zip(*g.rows))
        return g.key, {k: np.asarray(c, dtype=dt) for (k, dt), c in zip(FIELDS.items(), cols)}, ""


def write_config(path: Path, log_dir: Path, threads: int, fp16: bool = True) -> Path:
    """An analysis config for one-visit bulk analysis: many positions in parallel, one search
    thread each, fixed board orientation (``nnRandomize = false``), values from Black's side."""
    path.write_text("\n".join([
        f"logDir = {log_dir}",
        "logToStderr = false",
        "reportAnalysisWinratesAs = BLACK",
        "maxVisits = 1",
        f"numAnalysisThreads = {threads}",
        "numSearchThreadsPerAnalysisThread = 1",
        f"nnMaxBatchSize = {threads}",
        "nnCacheSizePowerOfTwo = 16",
        "nnMutexPoolSizePowerOfTwo = 12",
        "nnRandomize = false",
        f"cudaUseFP16 = {'true' if fp16 else 'false'}",
        "",
    ]), encoding="utf-8")
    return path


class Engine:
    """A running ``katago analysis`` process."""

    def __init__(self, exe: Path, model: Path, config: Path, env: Mapping[str, str],
                 query_options: Mapping[str, object] | None = None) -> None:
        self.query_options = dict(query_options or {})
        self.proc = subprocess.Popen(
            [str(exe), "analysis", "-config", str(config), "-model", str(model)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env=dict(env), bufsize=1 << 20)
        self.stderr: list[str] = []
        ready = threading.Event()

        def drain() -> None:
            for line in self.proc.stderr:
                self.stderr.append(line.rstrip())
                if "ready to begin handling requests" in line:
                    ready.set()
            ready.set()

        threading.Thread(target=drain, daemon=True).start()
        ready.wait()
        if self.proc.poll() is not None:
            raise RuntimeError("KataGo exited:\n" + "\n".join(self.stderr[-20:]))

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def analyze(self, games: Sequence[tuple[str, str]], in_flight: int = 256
                ) -> Iterator[tuple[str, dict[str, np.ndarray] | None, str]]:
        """``(key, arrays, error)`` for every ``(key, sgf)`` game, in the order they finish;
        ``arrays`` is None when the engine rejected the game (``error`` says why)."""
        collector = Collector()
        lock = threading.Lock()
        slots = threading.Semaphore(in_flight)
        failed: list[Exception] = []

        def feed() -> None:
            try:
                for i, (key, sgf) in enumerate(games):
                    colors, points = game_points(sgf)
                    slots.acquire()
                    with lock:
                        collector.add(str(i), key, points)
                    self.proc.stdin.write(json.dumps(query(str(i), colors, points,
                                                           **self.query_options)) + "\n")
                    self.proc.stdin.flush()
            except (OSError, ValueError) as e:  # surfaced by the reader below
                failed.append(e)
                self.proc.stdin.close()  # the engine finishes what it has, then exits

        threading.Thread(target=feed, daemon=True).start()
        done = 0
        while done < len(games):
            line = self.proc.stdout.readline()
            if not line:
                reason = repr(failed[0]) if failed else "\n".join(self.stderr[-20:])
                raise RuntimeError(f"KataGo stopped after {done} games: {reason}")
            with lock:
                out = collector.take(json.loads(line))
            if out is not None:
                done += 1
                slots.release()
                yield out
        self.warnings = collector.warnings
