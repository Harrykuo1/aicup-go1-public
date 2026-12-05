import csv

import pytest

from aicup_go.submit.formats import (
    PLAYER_SUBMISSION_COLUMNS,
    QUESTION_COLUMNS,
    CandidateGame,
    FormatError,
    Question,
    question_pool,
    read_candidates,
    read_player_submission,
    read_questions,
    read_rank_submission,
    write_candidates,
    write_player_submission,
    write_questions,
    write_rank_submission,
)
from aicup_go.submit.validate import validate_player_submission, validate_rank_submission

SGF = "(;SZ[19];B[pd];W[dp])"


def make_questions():
    qs = []
    for pool in ("pub", "priv"):
        for i, n in enumerate((5, 10, 15, 20)):
            qs.append(Question(f"{pool}_q_{i:04d}", tuple([SGF] * n), tuple(["B"] * n)))
    return qs


POOLS = {pool: {f"{pool}_p_{i}" for i in range(10)} for pool in ("pub", "priv")}


def good_player_preds(questions):
    return {q.question_id: [f"{question_pool(q.question_id)}_p_{i}" for i in range(5)]
            for q in questions}


def test_questions_roundtrip(tmp_path):
    qs = make_questions()
    path = tmp_path / "q.csv"
    write_questions(path, qs)
    with open(path, newline="") as f:
        assert next(csv.reader(f)) == QUESTION_COLUMNS
    assert read_questions(path) == qs


def test_questions_reject_inconsistent_rows(tmp_path):
    path = tmp_path / "q.csv"
    row = ["pub_q_0000", "5"] + [SGF] * 4 + [""] * 16 + ["B"] * 5 + [""] * 15
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([QUESTION_COLUMNS, row])
    with pytest.raises(FormatError):
        read_questions(path)


def test_candidates_roundtrip(tmp_path):
    games = [CandidateGame("pub_g_1", "pub_p_1", SGF, "B")]
    path = tmp_path / "c.csv"
    write_candidates(path, games)
    assert read_candidates(path) == games


def test_valid_player_submission(tmp_path):
    qs = make_questions()
    path = tmp_path / "submission_player.csv"
    write_player_submission(path, good_player_preds(qs), [q.question_id for q in qs])
    with open(path, newline="") as f:
        assert next(csv.reader(f)) == PLAYER_SUBMISSION_COLUMNS
    assert len(read_player_submission(path)) == len(qs)
    assert validate_player_submission(path, qs, POOLS) == []


@pytest.mark.parametrize("problem", ["missing", "duplicate", "repeat", "cross_pool", "unknown"])
def test_player_submission_errors(tmp_path, problem):
    qs = make_questions()
    preds = good_player_preds(qs)
    order = [q.question_id for q in qs]
    if problem == "missing":
        order = order[:-1]
    elif problem == "duplicate":
        order = order + order[:1]
    elif problem == "repeat":
        preds["pub_q_0000"] = ["pub_p_0"] * 5
    elif problem == "cross_pool":
        preds["pub_q_0000"] = ["priv_p_0", "pub_p_1", "pub_p_2", "pub_p_3", "pub_p_4"]
    elif problem == "unknown":
        preds["pub_q_0000"] = ["pub_p_99", "pub_p_1", "pub_p_2", "pub_p_3", "pub_p_4"]
    path = tmp_path / "submission_player.csv"
    write_player_submission(path, preds, order)
    assert validate_player_submission(path, qs, POOLS) != []


def test_player_submission_wrong_header(tmp_path):
    path = tmp_path / "submission_player.csv"
    with open(path, "w", newline="") as f:
        csv.writer(f).writerow(["question_id", "top1", "top2", "top3", "top4", "top5"])
    assert validate_player_submission(path, make_questions(), POOLS) != []


def test_rank_submission(tmp_path):
    qs = make_questions()
    order = [q.question_id for q in qs]
    path = tmp_path / "submission_rank.csv"
    write_rank_submission(path, {qid: "3D" for qid in order}, order)
    assert read_rank_submission(path)[0] == (order[0], "3D")
    assert validate_rank_submission(path, qs) == []
    write_rank_submission(path, {qid: "3d" for qid in order}, order)
    assert validate_rank_submission(path, qs) != []
    write_rank_submission(path, {qid: "3D" for qid in order}, order[1:])
    assert validate_rank_submission(path, qs) != []


def test_validator_rejects_wrong_order_and_extra_fields(tmp_path):
    qs = make_questions()
    order = [q.question_id for q in qs]
    path = tmp_path / "p.csv"
    write_player_submission(path, good_player_preds(qs), order)
    assert validate_player_submission(path, qs, POOLS) == []
    write_player_submission(path, good_player_preds(qs), order[::-1])
    assert any("order" in e for e in validate_player_submission(path, qs, POOLS))
    write_rank_submission(path, {q: "3D" for q in order}, order)
    assert validate_rank_submission(path, qs) == []
    lines = path.read_text().splitlines()
    lines[1] += ",extra"
    path.write_text("\n".join(lines) + "\n")
    assert any("fields" in e for e in validate_rank_submission(path, qs))
