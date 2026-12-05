"""The level members of the player task (``level-lr``, ``level-match``), without a GPU."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.player.level_lr import LevelPoolMember, game_features
from aicup_go.rank.levelnet2 import LevelNet2
from aicup_go.submit.formats import CandidateGame, Question

FIXTURE = Path(__file__).parent / "fixtures" / "sample_train_A.csv"


def checkpoint(tmp_path) -> str:
    torch.manual_seed(0)
    path = tmp_path / "wl.pth"
    cfg = {"channels": 8, "blocks": 1, "level_dim": 4, "player_dim": 2}
    torch.save({"kind": "v2", "config": cfg, "players": 3,
                "state_dict": LevelNet2(8, 1, 4, 3, 2).state_dict(), "temperature": 50.0,
                "w_opp": 0.25}, path)
    return str(path)


def episode(rename=None) -> EpisodeInput:
    with open(FIXTURE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rename = rename or {}
    cands = [CandidateGame(f"g{i}", rename.get(f"p{i % 4}", f"p{i % 4}"), r["sgf_content"],
                           r["color"]) for i, r in enumerate(rows[:12])]
    qs = [Question("pub_q_0", (rows[0]["sgf_content"], rows[5]["sgf_content"]),
                   (rows[0]["color"], rows[5]["color"])),
          Question("pub_q_1", (rows[13]["sgf_content"],), (rows[13]["color"],))]
    return EpisodeInput({"pub": qs}, {"pub": cands})


def member(path, mode, **kw) -> LevelPoolMember:
    m = LevelPoolMember(path, mode=mode, processes=1, **kw)
    m.net().device = torch.device("cpu")
    m.net().model.to("cpu")
    return m


def test_game_features_are_two_log_posteriors():
    sums = np.random.default_rng(0).normal(size=(5, 2, 10)) * 30
    x = game_features(sums, 0.5, 20.0)
    assert x.shape == (5, 20)
    assert np.allclose(np.exp(x[:, :10]).sum(1), 1) and np.allclose(np.exp(x[:, 10:]).sum(1), 1)


def test_level_members_are_deterministic_and_ids_only_label(tmp_path):
    path = checkpoint(tmp_path)
    for mode in ("lr", "match"):
        cands, qids, s = member(path, mode).predict(episode())["pub"]
        assert cands == ["p0", "p1", "p2", "p3"] and qids == ["pub_q_0", "pub_q_1"]
        assert s.shape == (2, 4) and np.all(s <= 0) and np.all(np.isfinite(s))
        assert np.array_equal(s, member(path, mode).predict(episode())["pub"][2])
        rename = {"p0": "z9", "p1": "a1", "p2": "m5", "p3": "b2"}
        c2, _, s2 = member(path, mode).predict(episode(rename))["pub"]
        col = {c: i for i, c in enumerate(c2)}
        assert np.allclose(s2[:, [col[rename[c]] for c in cands]], s, atol=1e-8)


def test_chunks_only_split_the_work(tmp_path):
    path = checkpoint(tmp_path)
    a, b = member(path, "match", chunk=1), member(path, "match", chunk=500)
    sa, sb = a.predict(episode())["pub"][2], b.predict(episode())["pub"][2]
    assert a.cache.keys() == b.cache.keys()
    for k in a.cache:
        assert np.allclose(a.cache[k], b.cache[k], rtol=1e-5, atol=1e-4)
    assert np.allclose(sa, sb, atol=1e-4)
