"""The KataGo member: positions of the own moves, features and a deterministic pool fit.
Needs the Human SL assets under data/external/katago (skipped without them); runs on the CPU."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.katago.humannet import CKPT, KATAGO_PY
from aicup_go.submit.formats import CandidateGame, Question

pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(not (Path(KATAGO_PY).exists() and Path(CKPT).exists()),
                                 reason="KataGo Human SL assets not present")]
FIXTURE = Path(__file__).parent / "fixtures" / "sample_train_A.csv"


def episode() -> EpisodeInput:
    csv.field_size_limit(1 << 30)
    with open(FIXTURE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[:8]
    cands = [CandidateGame(f"g{i}", f"p{i % 4}", r["sgf_content"], r["color"])
             for i, r in enumerate(rows)]
    q = Question("pub_q_0", (rows[1]["sgf_content"], rows[5]["sgf_content"]),
                 (rows[1]["color"], rows[5]["color"]))
    return EpisodeInput({"pub": [q]}, {"pub": cands})


def test_kg_member_is_deterministic_and_reads_own_moves():
    from aicup_go.player.kg_lr import PARTS, WIDTH, KataGoPoolLR

    inp = episode()
    a = KataGoPoolLR(processes=1, batch=64, device="cpu", maxply=40, split=20)
    cands, qids, s = a.predict(inp)["pub"]
    assert cands == ["p0", "p1", "p2", "p3"] and qids == ["pub_q_0"] and s.shape == (1, 4)
    assert np.all(s <= 0) and np.isfinite(s).all()
    x = next(iter(a.cache.values()))
    assert x.shape == (len(PARTS) * WIDTH,) and np.abs(x).sum() > 0
    b = KataGoPoolLR(processes=1, batch=16, device="cpu", maxply=40, split=20)
    s2 = b.predict(inp)["pub"][2]
    np.testing.assert_allclose(s2, s, rtol=1e-5, atol=1e-5)  # other batches, same reading


def test_features_file_stands_in_for_the_network(tmp_path, monkeypatch):
    from aicup_go.bench.layout import candidates_file, player_test_file
    from aicup_go.player.kg_lr import KataGoPoolLR, cache_main
    from aicup_go.submit.formats import write_candidates, write_questions

    monkeypatch.setenv("PYTHONHASHSEED", "0")
    inp = episode()
    for pool in ("pub", "priv"):  # the same games in both pools: the cache reads both files
        write_candidates(tmp_path / candidates_file(pool), inp.candidates["pub"])
        write_questions(tmp_path / player_test_file(pool),
                        [Question(f"{pool}_q_0", q.sgfs, q.colors) for q in inp.questions["pub"]])
    out = tmp_path / "kg" / "features.npz"
    args = ["--test-dir", str(tmp_path), "--processes", "1", "--batch", "64", "--device", "cpu",
            "--maxply", "40", "--split", "20"]
    assert cache_main([*args, "--out", str(out)]) == 0
    assert cache_main([*args, "--out", str(tmp_path / "kg" / "again.npz")]) == 0
    digest = (tmp_path / "kg" / "features.npz.digest").read_text()
    assert digest == (tmp_path / "kg" / "again.npz.digest").read_text()
    direct = KataGoPoolLR(processes=1, batch=64, device="cpu", maxply=40, split=20)
    stored = KataGoPoolLR(device="cpu", maxply=40, split=20, features=str(out))
    np.testing.assert_array_equal(stored.predict(inp)["pub"][2], direct.predict(inp)["pub"][2])
    assert stored._net is None  # no network was loaded
    assert stored.params()["features"] == str(out)
    c03 = KataGoPoolLR(device="cpu", maxply=40, split=20, C=0.3, features=str(out))
    assert not np.array_equal(c03.predict(inp)["pub"][2], direct.predict(inp)["pub"][2])
    dev = KataGoPoolLR(device="cpu", maxply=40, split=20, C=0.3, features=str(out),
                       parts=("dev_open", "dev_mid"))
    sd = dev.predict(inp)["pub"][2]
    assert np.isfinite(sd).all() and not np.array_equal(sd, c03.predict(inp)["pub"][2])
    assert dev.params()["parts"] == ["dev_open", "dev_mid"] and "parts" not in c03.params()
    with pytest.raises(ValueError, match="parts"):
        KataGoPoolLR(device="cpu", parts=("dev",))
    with pytest.raises(ValueError, match="needs"):
        KataGoPoolLR(device="cpu", maxply=160, split=20, features=str(out))
    other = EpisodeInput({"pub": [Question("pub_q_1", (inp.candidates["pub"][0].sgf + " ",),
                                           ("B",))]}, inp.candidates)
    with pytest.raises(ValueError, match="not in"):
        stored.predict(other)


def test_own_positions_takes_an_optional_komi():
    """A fourth job item is White's komi; none (or 6.5) reads exactly as without it, 0 changes only the globals."""
    from aicup_go.player import kg_lr
    from aicup_go.player.kg_head import MoveReader

    csv.field_size_limit(1 << 30)
    with open(FIXTURE, newline="", encoding="utf-8") as f:
        row = next(iter(csv.DictReader(f)))
    kg_lr._init(MoveReader(device="cpu").net().config)
    job = (row["sgf_content"], row["color"], 40)
    a = kg_lr.own_positions(job)
    for same in (job + (None,), job + (6.5,)):
        for x, y in zip(a, kg_lr.own_positions(same)):
            np.testing.assert_array_equal(x, y)
    d = kg_lr.own_positions(job + (0.0,))
    np.testing.assert_array_equal(a[0], d[0])
    np.testing.assert_array_equal(a[2], d[2])
    assert not np.array_equal(a[1], d[1])
