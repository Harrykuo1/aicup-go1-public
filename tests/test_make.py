"""Upload files: decision rule, order, validation, manifest and ledger, on toy files."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from aicup_go.bench.layout import answers_file, candidates_file, player_test_file
from aicup_go.submit.formats import (
    CandidateGame,
    Question,
    write_candidates,
    write_questions,
)
from aicup_go.submit.make import main, predictions

FIXTURE = Path(__file__).parent / "fixtures" / "sample_train_A.csv"


class StubRank:
    name = "stub"

    def predict(self, inp):
        (pool, qs), = inp.questions.items()
        # mass split between levels 3 and 5: argmax picks 3, the expected score picks 4
        p = np.zeros((len(qs), 10))
        p[:, 3], p[:, 5] = 0.40, 0.35
        p[:, 4] = 0.25
        return {pool: ([q.question_id for q in qs], p)}


def test_rank_decision_rules():
    qs = {"pub": [Question("pub_q_1", ("x",), ("B",))],
          "priv": [Question("priv_q_1", ("x",), ("B",))]}
    empty = {"pub": [], "priv": []}
    assert predictions(StubRank(), "rank", qs, empty, "argmax") == {"pub_q_1": "A",
                                                                   "priv_q_1": "A"}
    assert predictions(StubRank(), "rank", qs, empty, "expected")["pub_q_1"] == "1D"


def toy_player_files(root: Path) -> None:
    with open(FIXTURE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for pool in ("pub", "priv"):
        cands = [CandidateGame(f"{pool}_g_{i:03d}", f"{pool}_p_{i % 5:04d}", r["sgf_content"],
                               r["color"]) for i, r in enumerate(rows[:15])]
        write_candidates(root / candidates_file(pool), cands)
        qs = [Question(f"{pool}_q_{k:04d}", (rows[15 + k]["sgf_content"],),
                       (rows[15 + k]["color"],)) for k in range(4)]
        write_questions(root / player_test_file(pool), qs)
        (root / "answers").mkdir(exist_ok=True)
        with open(root / answers_file("player", pool), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["question_id", "answer"])
            for k in range(4):
                w.writerow([f"{pool}_q_{k:04d}", f"{pool}_p_{k % 5:04d}"])


def test_player_rehearsal_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    toy_player_files(tmp_path)
    out = tmp_path / "out"
    args = ["--task", "player", "--version", "v0.0.1", "--method", "b0-player",
            "--test-dir", str(tmp_path), "--out-root", str(out), "--rehearsal", "--repeat",
            "--answers-dir", str(tmp_path), "--allow-dirty"]
    assert main(args) == 0
    folder = out / "player" / "v0.0.1"
    with open(folder / "player_v0.0.1.csv", newline="", encoding="utf-8") as f:
        ids = [r["question_id"] for r in csv.DictReader(f)]
    assert ids == [f"pub_q_{k:04d}" for k in range(4)] + [f"priv_q_{k:04d}" for k in range(4)]
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["repeat_identical"] is True and manifest["rehearsal"] is True
    assert 0.0 <= manifest["rehearsal_score"] <= 1.0
    assert set(manifest["inputs"]) == {"questions_pub", "questions_priv", "candidates_pub",
                                       "candidates_priv"}
    assert not (out / "player" / "ledger.csv").exists()  # rehearsals never touch the ledger
    with pytest.raises(SystemExit, match="exists"):
        main(args)  # a produced file is never overwritten


def test_ledger_row_for_real_files(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    toy_player_files(tmp_path)
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="400"):  # real files must have the official shape
        main(["--task", "player", "--version", "v0.0.2", "--method", "b0-player",
              "--test-dir", str(tmp_path), "--out-root", str(out), "--allow-dirty"])
    assert not (out / "player" / "v0.0.2").exists()
    assert main(["--task", "player", "--version", "v0.0.2", "--method", "b0-player",
                 "--test-dir", str(tmp_path), "--out-root", str(out), "--note", "toy",
                 "--allow-dirty", "--no-structure-check"]) == 0
    with open(out / "player" / "ledger.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and rows[0]["version"] == "v0.0.2" and rows[0]["note"] == "toy"
    with pytest.raises(SystemExit, match="only for rehearsals"):
        main(["--task", "player", "--version", "v0.0.3", "--method", "b0-player",
              "--test-dir", str(tmp_path), "--out-root", str(out), "--answers-dir",
              str(tmp_path), "--allow-dirty"])


def test_swapped_pools_are_refused(tmp_path, monkeypatch):
    # the public file given as the private one (and the other way round) is refused
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    toy_player_files(tmp_path)
    pub, priv = tmp_path / player_test_file("pub"), tmp_path / player_test_file("priv")
    text = pub.read_text(encoding="utf-8")
    pub.write_text(priv.read_text(encoding="utf-8"), encoding="utf-8")
    priv.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit, match="another pool"):
        main(["--task", "player", "--version", "v0.0.4", "--method", "b0-player",
              "--test-dir", str(tmp_path), "--out-root", str(tmp_path / "out"), "--rehearsal",
              "--allow-dirty"])


class NanRank(StubRank):
    def predict(self, inp):
        res = super().predict(inp)
        (pool, (qids, p)), = res.items()
        p = p.copy()
        p[0, 2] = np.nan
        return {pool: (qids, p)}


def test_non_finite_scores_stop_before_any_answer():
    # a NaN score stops the run before it becomes an answer
    qs = {"pub": [Question("pub_q_1", ("x",), ("B",))],
          "priv": [Question("priv_q_1", ("x",), ("B",))]}
    with pytest.raises(ValueError, match="non-finite"):
        predictions(NanRank(), "rank", qs, {"pub": [], "priv": []}, "expected")
