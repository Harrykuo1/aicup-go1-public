import csv

import pytest

from aicup_go.submit.checks import structure_problems
from aicup_go.submit.formats import (
    CandidateGame,
    FormatError,
    Question,
    read_candidates,
    read_player_submission,
    read_questions,
    write_candidates,
    write_player_submission,
    write_questions,
)
from aicup_go.submit.v2 import SAMPLE, combine, official, relabel, relabeled, set_files

SGF = "(;SZ[19];B[pd];W[dd];B[pp])"


def toy_v2(d):
    """Two questions and six candidates per set, files named as in the v2 zip."""
    d.mkdir()
    sample = []
    for s in ("pub", "priv", "pub2", "priv2"):
        qf, cf = set_files(d, s)
        qs = [Question(f"{s}_q_000{i}", (SGF,) * i, ("B", "W")[:i]) for i in (1, 2)]
        write_questions(qf, qs)
        write_candidates(cf, [CandidateGame(f"{s}_g_{i}{c}", f"{s}_p_000{i}", SGF, c)
                              for i in range(1, 7) for c in "BW"])
        sample += [q.question_id for q in qs]
    with open(d / SAMPLE, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"])
        w.writerows([[q] + [f"{q.split('_q_')[0]}_p_000{i}" for i in range(1, 6)]
                     for q in sample])
    return d


def answers(sets, prefix=lambda s: s):
    return {f"{prefix(s)}_q_000{i}": [f"{prefix(s)}_p_000{j}" for j in (6, 5, 4, 3, 2)]
            for s in sets for i in (1, 2)}


def test_ids_round_trip_and_never_collide():
    assert relabeled("pub2_q_0001", "pub", "q") == "pub_q_v2-0001"
    assert relabeled("priv2_g_0000001", "priv", "g") == "priv_g_v2-0000001"
    for x in ("pub2_q_0001", "priv2_p_0600", "pub2_g_0000001"):
        pool, kind = x.split("2_")[0], x.split("_")[1]
        assert official(relabeled(x, pool, kind)) == x
    with pytest.raises(FormatError):
        relabeled("priv2_q_0001", "pub", "q")  # the other pool
    with pytest.raises(FormatError):
        relabeled("pub_q_0001", "pub", "q")  # an original id
    with pytest.raises(FormatError):
        official("pub_q_0001")


def test_relabel_writes_the_added_set_under_the_original_names(tmp_path):
    d = toy_v2(tmp_path / "v2")
    counts = relabel(d, tmp_path / "out")
    assert counts["pub2 questions"] == 2 and counts["priv2 candidate games"] == 12
    qs = read_questions(set_files(tmp_path / "out", "pub")[0])
    assert [q.question_id for q in qs] == ["pub_q_v2-0001", "pub_q_v2-0002"]
    assert qs[1].colors == ("B", "W") and qs[1].sgfs == (SGF, SGF)
    cs = read_candidates(set_files(tmp_path / "out", "priv")[1])
    assert cs[0].player_id == "priv_p_v2-0001" and cs[0].game_id == "priv_g_v2-1B"


def test_combine_joins_maps_back_and_keeps_the_original_rows(tmp_path):
    d = toy_v2(tmp_path / "v2")
    old = tmp_path / "old.csv"
    write_player_submission(old, answers(("pub", "priv")),
                            ["pub_q_0001", "pub_q_0002", "priv_q_0001", "priv_q_0002"])
    new = tmp_path / "new.csv"
    rel = {official_q: top for official_q, top in answers(
        ("pub", "priv"), prefix=lambda s: s).items()}
    rel = {k.replace("_q_000", "_q_v2-000"): [p.replace("_p_000", "_p_v2-000") for p in v]
           for k, v in rel.items()}
    write_player_submission(new, rel, sorted(rel))
    out = tmp_path / "up" / "player_v9.csv"
    m = combine(d, old, new, out)
    rows = read_player_submission(out)
    assert m["rows"] == 8 and [q for q, _ in rows][:4] == [
        "pub_q_0001", "pub_q_0002", "priv_q_0001", "priv_q_0002"]
    assert dict(rows)["priv2_q_0002"] == ("priv2_p_0006", "priv2_p_0005", "priv2_p_0004",
                                          "priv2_p_0003", "priv2_p_0002")
    assert dict(rows)["pub_q_0001"] == dict(read_player_submission(old))["pub_q_0001"]
    with pytest.raises(SystemExit, match="exists"):
        combine(d, old, new, out)


def test_combine_refuses_a_missing_question_or_a_wrong_candidate(tmp_path):
    d = toy_v2(tmp_path / "v2")
    old = tmp_path / "old.csv"
    a = answers(("pub", "priv"))
    write_player_submission(old, a, ["pub_q_0001", "pub_q_0002", "priv_q_0001"])  # one missing
    rel = {k.replace("_q_000", "_q_v2-000"): [p.replace("_p_000", "_p_v2-000") for p in v]
           for k, v in a.items()}
    new = tmp_path / "new.csv"
    write_player_submission(new, rel, sorted(rel))
    with pytest.raises(SystemExit, match="original"):
        combine(d, old, new, tmp_path / "x.csv")
    write_player_submission(old, a, sorted(a))
    rel["pub_q_v2-0001"] = ["pub_p_v2-0001", "pub_p_v2-0002", "pub_p_v2-0003",
                            "pub_p_v2-0004", "pub_p_v2-0099"]  # not a candidate
    write_player_submission(new, rel, sorted(rel))
    with pytest.raises(SystemExit, match="failed validation"):
        combine(d, old, new, tmp_path / "y.csv")
    assert not (tmp_path / "y.csv").exists()


def test_v2_shape_allows_white_and_the_v1_shape_does_not():
    qs = {p: [Question(f"{p}_q_1", (SGF,), ("W",))] for p in ("pub", "priv")}
    cs = {p: [CandidateGame(f"{p}_g_1", f"{p}_p_1", SGF, "W")] for p in ("pub", "priv")}
    v1 = structure_problems("player", qs, cs)
    v2 = structure_problems("player", qs, cs, "v2")
    assert any("not all black" in x for x in v1) and any("not black" in x for x in v1)
    assert not any("black" in x for x in v2)
    assert any("expected 600 x 10" in x for x in v2)
    with pytest.raises(ValueError):
        structure_problems("rank", qs, cs, "v2")
