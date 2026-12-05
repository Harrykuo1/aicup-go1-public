"""The personal-vector player (``aicup_go.player.persona``)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.common.windows import style_windows
from aicup_go.player.persona import (
    PersonaPlayer,
    best_level,
    best_levels,
    candidate_mods,
    fit_vector,
    fit_vectors,
    mean_loglik,
    score_candidates,
    trunk_features,
)
from aicup_go.rank.levelnet import ALL
from aicup_go.rank.levelnet2 import LevelNet2
from aicup_go.submit.formats import CandidateGame, Question

FIXTURE = Path(__file__).parent / "fixtures" / "sample_train_A.csv"
CFG = {"channels": 8, "blocks": 1, "level_dim": 4, "player_dim": 16, "player_l2": 1e-3}


def fixture_rows():
    with open(FIXTURE, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def tiny_net() -> LevelNet2:
    torch.manual_seed(0)
    net = LevelNet2(CFG["channels"], CFG["blocks"], CFG["level_dim"], 3, CFG["player_dim"])
    with torch.no_grad():  # the trained network's level and personal parts are not zero
        torch.nn.init.normal_(net.film_level.weight, std=0.5)
        torch.nn.init.normal_(net.film_player.weight, std=0.5)
    return net.eval()


def save(tmp_path) -> Path:
    path = tmp_path / "net.pth"
    torch.save({"config": CFG, "players": 3, "state_dict": tiny_net().state_dict()}, path)
    return path


def test_the_fitted_vector_explains_its_own_moves_better():
    net = tiny_net()
    for q in net.parameters():
        q.requires_grad_(False)
    rows = fixture_rows()[:4]
    h, t = trunk_features(net, [style_windows(r["sgf_content"], r["color"], 0, ALL)
                                for r in rows], torch.device("cpu"))
    level = best_level(net, h, t)
    zero = torch.zeros(16)
    levels = [mean_loglik(net, h, t, lv, zero) for lv in range(10)]
    assert level == int(np.argmax(levels))
    vec = fit_vector(net, h, t, level, 30, 0.05, 1e-3)
    assert mean_loglik(net, h, t, level, vec) > mean_loglik(net, h, t, level, zero) + 1e-3


def episode(rows, pools=("pub", "priv")) -> EpisodeInput:
    cands = [CandidateGame(f"g{i}", f"p{i % 4}", r["sgf_content"], r["color"])
             for i, r in enumerate(rows[:12])]
    qs = [Question(f"{p}_q_0", (rows[12]["sgf_content"], rows[13]["sgf_content"]),
                   (rows[12]["color"], rows[13]["color"])) for p in pools]
    return EpisodeInput({p: [q] for p, q in zip(pools, qs)}, {p: cands for p in pools})


def player(path, **kw) -> PersonaPlayer:
    m = PersonaPlayer(str(path), steps=20, processes=1, **kw)
    m.device = torch.device("cpu")
    m.net.to(m.device)
    return m


def test_player_scores_every_candidate_once_and_its_checks(tmp_path):
    rows = fixture_rows()
    path = save(tmp_path)
    inp = episode(rows)
    m = player(path)
    out = m.predict(inp)
    assert len(m.cache) == 4  # pub and priv share the candidates: one fit each
    for pool in ("pub", "priv"):
        cands, qids, s = out[pool]
        assert qids == [f"{pool}_q_0"]
        assert cands == ["p0", "p1", "p2", "p3"] and s.shape == (1, 4)
        assert np.isfinite(s).all() and (s < 0).all()
    np.testing.assert_array_equal(out["pub"][2], out["priv"][2])
    _, _, flat = player(path, vector=False).predict(inp)["pub"]
    assert not np.allclose(flat, out["pub"][2])
    _, _, mixed = player(path, shuffle_refs=True).predict(inp)["pub"]
    assert not np.allclose(mixed, out["pub"][2])
    assert m.params()["vector"] is True and m.params()["max_games"] == 20
    few = player(path, max_games=2)
    games = [(r["sgf_content"], "B") for r in rows[:5]]
    picked = few._chosen(games)
    assert len(picked) == 2 and picked == few._chosen(list(reversed(games)))  # not the order


def test_batched_scoring_and_fitting_equal_one_at_a_time():
    net = tiny_net()
    for q in net.parameters():
        q.requires_grad_(False)
    rows = fixture_rows()
    feats = [trunk_features(net, [style_windows(r["sgf_content"], r["color"], 0, ALL)
                                  for r in rows[i:i + 2]], torch.device("cpu"))
             for i in (0, 2, 4)]
    hs, ts = [f[0] for f in feats], [f[1] for f in feats]
    levels = best_levels(net, hs, ts)
    assert levels == [best_level(net, h, t) for h, t in zip(hs, ts)]
    together = fit_vectors(net, hs, ts, levels, 25, 0.05, 1e-3)
    for i in range(3):
        alone = fit_vector(net, hs[i], ts[i], levels[i], 25, 0.05, 1e-3)
        torch.testing.assert_close(together[i], alone, rtol=1e-4, atol=1e-5)
    mods = candidate_mods(net, torch.tensor(levels), together)
    got = score_candidates(net, hs[0], ts[0], mods, budget=300)  # several candidates a step
    want = [mean_loglik(net, hs[0], ts[0], levels[i], together[i]) for i in range(3)]
    np.testing.assert_allclose(got.numpy(), want, rtol=1e-5, atol=1e-6)
