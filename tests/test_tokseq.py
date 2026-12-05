"""Go-token sequence model (``aicup_go.player.tokseq``)."""

from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.common import movetokens as mt
from aicup_go.player import tokseq
from aicup_go.player.style import exam_loss, ge2e_loss, held_out, mixup_loss
from aicup_go.player.tokseq import (
    DEFAULTS,
    Batches,
    Corpus,
    TokSeqNet,
    TokSeqPlayer,
    columns,
    game_vectors,
    groups_of,
    vocab_tensors,
    window,
)
from aicup_go.submit.formats import CandidateGame, Question

FIXTURE = Path(__file__).parent / "fixtures" / "sample_train_A.csv"
# zero_init 0: a random transformer, so the order checks below see a model that reads order
SMALL = {"dim": 16, "heads": 2, "layers": 1, "moves": 24, "players": 4, "games": 2,
         "zero_init": 0}


def fixture_rows():
    with open(FIXTURE, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def setup(opp: bool = False):
    rows = fixture_rows()
    games = [(r["sgf_content"], r["color"]) for r in rows]
    vocab = mt.build_vocab(mt.shape_hashes(games, opp, 1), 2, 500)
    corpus = Corpus.build(mt.tables(games, vocab, opp, 1))
    return rows, games, vocab, corpus


def net_of(cfg: dict, vocab) -> TokSeqNet:
    sizes = mt.sizes_of(vocab)
    torch.manual_seed(0)
    return TokSeqNet(cfg, [sizes[f] for f in mt.fields_of(cfg["fields"], bool(cfg["opp"]))])


def save(tmp_path, name: str, cfg: dict, vocab) -> Path:
    net = net_of(cfg, vocab)
    path = tmp_path / f"{name}.pth"
    torch.save({"config": cfg, "fields": list(mt.fields_of(cfg["fields"], bool(cfg["opp"]))),
                "vocab": vocab_tensors(vocab), "state_dict": net.state_dict(),
                "raw_state_dict": net.state_dict(), "step": 0}, path)
    return path


def episode(rows) -> EpisodeInput:
    cands = [CandidateGame(f"g{i}", f"p{i % 4}", r["sgf_content"], r["color"])
             for i, r in enumerate(rows)]
    q = Question("pub_q_0", (rows[0]["sgf_content"], rows[5]["sgf_content"]),
                 (rows[0]["color"], rows[5]["color"]))
    return EpisodeInput({"pub": [q]}, {"pub": cands})


def player(path, **kw) -> TokSeqPlayer:
    m = TokSeqPlayer(str(path), processes=1, **kw)
    m.device = torch.device("cpu")
    m.model.to(m.device)
    return m


def test_windows_are_consecutive_rows_padded():
    _, _, _, corpus = setup()
    cols = columns({**DEFAULTS, **SMALL})
    n = int(corpus.offsets[1] - corpus.offsets[0])
    tok, ply, mask, own = window(corpus, 0, cols, 24, n - 10)
    assert mask.sum() == 10 and own[:10].all() and not own[10:].any()
    assert np.array_equal(ply[:10], corpus.ply[n - 10:n]) and np.all(tok[10:] == 0)
    assert np.array_equal(tok[:10], corpus.ids[n - 10:n][:, cols].astype(np.int64))


def test_batches_draw_distinct_players():
    _, _, _, corpus = setup()
    cfg = {**DEFAULTS, **SMALL}
    groups = [np.arange(i, 20, 5) for i in range(5)]
    b = Batches(corpus, groups, columns(cfg), cfg).batch(np.random.default_rng(0))
    assert b["tok"].shape == (4, 2, 24, len(columns(cfg)))
    assert b["mask"].all() and b["own"].all()  # every fixture game is longer than 24 own moves


def test_padding_is_ignored_and_order_is_read_only_with_keep():
    _, _, vocab, corpus = setup()
    for reader, order, reads_order in (("mean", "keep", False), ("transformer", "none", False),
                                       ("transformer", "keep", True)):
        cfg = {**DEFAULTS, **SMALL, "reader": reader, "order": order}
        net = net_of(cfg, vocab).eval()
        cols = columns(cfg)
        tok, ply, mask, own = (torch.from_numpy(x)[None] for x in window(corpus, 0, cols, 24, 0))
        with torch.no_grad():
            base = net(tok, ply, mask, own)
            pad = [torch.cat([x, torch.zeros_like(x[:, :8])], 1) for x in (tok, ply, mask, own)]
            assert torch.allclose(net(*pad), base, atol=1e-5)
            perm = torch.randperm(24, generator=torch.Generator().manual_seed(1))
            moved = net(tok[:, perm], ply, mask, own)  # the moves at other positions
            assert torch.allclose(moved, base, atol=1e-5) != reads_order


def test_player_scores_and_scramble_check(tmp_path):
    rows, _, vocab, _ = setup()
    inp = episode(rows)
    for reader, order, changes in (("mean", "keep", False), ("transformer", "none", False),
                                   ("transformer", "keep", True)):
        cfg = {**DEFAULTS, **SMALL, "reader": reader, "order": order}
        path = save(tmp_path, f"{reader}-{order}", cfg, vocab)
        cands, qids, s = player(path).predict(inp)["pub"]
        assert cands == ["p0", "p1", "p2", "p3"] and qids == ["pub_q_0"] and s.shape == (1, 4)
        assert np.all(np.abs(s) <= 1 + 1e-9)
        m = player(path, scramble=True)
        _, _, t = m.predict(inp)["pub"]
        assert (not np.allclose(s, t, atol=1e-6)) == changes
        ids = np.arange(60)[:, None].repeat(3, 1)
        mixed = m._scrambled("x", ids)[:, 0]  # each chunk of 24 keeps its rows
        for a in range(0, 60, 24):
            assert sorted(mixed[a:a + 24]) == list(range(a, min(a + 24, 60)))
        assert not np.array_equal(mixed, np.arange(60))


def test_inference_averages_own_moves_over_chunks(tmp_path):
    _, _, vocab, corpus = setup(opp=True)
    cfg = {**DEFAULTS, **SMALL, "opp": 1}
    path = save(tmp_path, "opp", cfg, vocab)
    m = player(path)
    vec = m.vectors([(corpus.ply[corpus.offsets[0]:corpus.offsets[1]],
                      corpus.ids[corpus.offsets[0]:corpus.offsets[1]])])[0]
    n = int(corpus.offsets[1])
    cols = columns(cfg)
    total, count = torch.zeros(16, dtype=torch.float64), 0
    with torch.no_grad():
        for a in range(0, n, 24):
            tok, ply, mask, own = (torch.from_numpy(x)[None] for x in window(corpus, 0, cols, 24, a))
            out = m.model.outputs(tok, ply, mask)[0].double()
            keep = (mask & own)[0]
            total += out[keep].sum(0)
            count += int(keep.sum())
    want = (total / count).numpy()
    np.testing.assert_allclose(vec, want / np.linalg.norm(want), atol=1e-6)
    own_rows = int((corpus.ids[:n, mt.COL["side"]] == 2).sum())
    assert count == own_rows < n


def test_a_few_training_steps_lower_the_loss():
    _, _, vocab, corpus = setup()
    cfg = {**DEFAULTS, **SMALL}
    torch.manual_seed(0)
    net = net_of(cfg, vocab)
    groups = [np.arange(i, 20, 5) for i in range(5)]
    data = Batches(corpus, groups, columns(cfg), cfg)
    batch = data.batch(np.random.default_rng(0))
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    scale = torch.tensor(10.0)
    losses = []
    for _ in range(30):
        loss, _ = ge2e_loss(game_vectors(net, batch, torch.device("cpu")), scale)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert np.isfinite(losses).all() and losses[-1] < losses[0] - 0.1


def test_zero_init_starts_as_the_mean_reader():
    _, _, vocab, corpus = setup()
    mean = net_of({**DEFAULTS, **SMALL, "reader": "mean"}, vocab).eval()
    tok, ply, mask, own = (torch.from_numpy(x)[None]
                           for x in window(corpus, 0, columns({**DEFAULTS, **SMALL}), 24, 0))
    with torch.no_grad():
        want = mean(tok, ply, mask, own)
        for order in ("keep", "rel", "none"):
            cfg = {**DEFAULTS, **SMALL, "order": order, "zero_init": 1}
            net = net_of(cfg, vocab).eval()  # the same draws for the shared parts
            assert torch.equal(net(tok, ply, mask, own), want)


def test_rel_reads_order_and_gaps_not_the_ply():
    _, _, vocab, corpus = setup()
    cfg = {**DEFAULTS, **SMALL, "order": "rel"}
    net = net_of(cfg, vocab).eval()
    with torch.no_grad():
        torch.nn.init.normal_(net.reader.rel.weight, std=1.0)
    tok, ply, mask, own = (torch.from_numpy(x)[None]
                           for x in window(corpus, 0, columns(cfg), 24, 0))
    with torch.no_grad():
        base = net(tok, ply, mask, own)
        assert torch.allclose(net(tok, ply + 37, mask, own), base, atol=1e-5)  # gaps only
        perm = torch.randperm(24, generator=torch.Generator().manual_seed(1))
        assert not torch.allclose(net(tok[:, perm], ply, mask, own), base, atol=1e-5)
        pad = [torch.cat([x, torch.zeros_like(x[:, :8])], 1) for x in (tok, ply, mask, own)]
        assert torch.allclose(net(*pad), base, atol=1e-5)
    net.train()  # training reads the same way
    with torch.no_grad():
        assert torch.allclose(net(tok, ply, mask, own), base, atol=1e-5)


def test_phase_scramble_keeps_each_rows_phase_and_side(tmp_path):
    _, _, vocab, corpus = setup(opp=True)
    cfg = {**DEFAULTS, **SMALL, "opp": 1}
    m = player(save(tmp_path, "opp", cfg, vocab), scramble="phase")
    ids = corpus.ids[corpus.offsets[0]:corpus.offsets[1]]
    mixed = m._scrambled("x", ids)
    cols = [mt.COL["phase"], mt.COL["side"]]
    assert np.array_equal(mixed[:, cols], ids[:, cols]) and not np.array_equal(mixed, ids)
    for a in range(0, len(ids), 24):  # each chunk keeps its rows
        assert sorted(map(tuple, mixed[a:a + 24])) == sorted(map(tuple, ids[a:a + 24]))


def test_shuffled_references_keep_candidates_and_move_scores(tmp_path):
    rows, _, vocab, _ = setup()
    path = save(tmp_path, "mean", {**DEFAULTS, **SMALL, "reader": "mean"}, vocab)
    inp = episode(rows)
    cands, _, s = player(path).predict(inp)["pub"]
    c1, _, t1 = player(path, shuffle_refs=True).predict(inp)["pub"]
    _, _, t2 = player(path, shuffle_refs=True).predict(inp)["pub"]
    assert c1 == cands and np.array_equal(t1, t2) and not np.allclose(s, t1)


def fake_role(rows, colors=None):
    """A corpus of the fixture games for ``train``: ten players with two games each."""
    corpus = SimpleNamespace(sgf=[r["sgf_content"] for r in rows],
                             color=colors or [r["color"] for r in rows],
                             player_id=[f"p{i // 2}" for i in range(len(rows))])
    return lambda *a, **k: (None, corpus, np.ones(len(rows), dtype=bool))


def run_train(tmp_path, monkeypatch, name, *extra):
    monkeypatch.setattr(tokseq, "load_role", fake_role(fixture_rows()))
    before = set((tmp_path / "runs").glob("*")) if (tmp_path / "runs").exists() else set()
    assert tokseq.train(["--name", name, "--runs", str(tmp_path / "runs"),
                         "--cache", str(tmp_path / "cache"),
                         "--processes", "1", "--allow-dirty", "--dim", "16", "--heads", "2",
                         "--layers", "1", "--moves", "24", "--players", "3", "--games", "2",
                         "--val-players", "0.3", "--vocab-games", "20", "--min-count", "2",
                         "--steps", "8", "--warmup", "2", "--field-drop", "0.1",
                         *extra]) == 0
    (run,) = set((tmp_path / "runs").glob("*")) - before
    return run


def test_resume_continues_the_same_run(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    pids = [f"p{i}" for i in range(10)]
    held = [held_out(p, 0.3) for p in pids]
    assert 1 <= sum(held) <= 6  # some held-out players, at least 3 training players
    whole = run_train(tmp_path, monkeypatch, "whole")
    short = run_train(tmp_path, monkeypatch, "short", "--stop-frac", "0.25")
    resumed = run_train(tmp_path, monkeypatch, "resumed",
                        "--resume", str(short / "checkpoint_0.25.pth"))
    a = torch.load(whole / "final_model.pth", map_location="cpu")
    b = torch.load(resumed / "final_model.pth", map_location="cpu")
    for key in ("state_dict", "raw_state_dict"):
        assert a[key].keys() == b[key].keys()
        for k in a[key]:
            assert torch.equal(a[key][k], b[key][k]), (key, k)
    with open(whole / "history.csv", encoding="utf-8") as f:
        h_whole = list(csv.DictReader(f))
    with open(resumed / "history.csv", encoding="utf-8") as f:
        h_res = list(csv.DictReader(f))
    assert [r["step"] for r in h_whole] == [r["step"] for r in h_res] == ["2", "4", "8"]
    assert [r["val_loss"] for r in h_whole] == [r["val_loss"] for r in h_res]


def test_zero_steps_saves_the_untrained_network(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    run = run_train(tmp_path, monkeypatch, "init", "--steps", "0")
    ck = torch.load(run / "final_model.pth", map_location="cpu")
    assert ck["step"] == 0
    for k in ck["state_dict"]:
        assert torch.equal(ck["state_dict"][k], ck["raw_state_dict"][k])
    with open(run / "history.csv", encoding="utf-8") as f:
        assert [r["step"] for r in csv.DictReader(f)] == ["0"]


def test_black_only_groups():
    rows = fixture_rows()
    colors = ["B" if i % 4 < 2 else "W" for i in range(len(rows))]
    _, corpus, _ = fake_role(rows, colors)()
    own = np.ones(len(rows), dtype=np.int64)
    cfg = {**DEFAULTS, "games": 1, "val_players": 0.0}
    both, _ = groups_of(corpus, np.arange(len(rows)), own, cfg, False, 0)
    black, _ = groups_of(corpus, np.arange(len(rows)), own, {**cfg, "colors": "B"}, False, 0)
    assert sum(len(g) for g in both) == len(rows)
    assert sorted(int(i) for g in black for i in g) == [i for i in range(len(rows))
                                                        if colors[i] == "B"]


def test_ensemble_adds_each_checkpoints_z_scores(tmp_path, monkeypatch):
    from aicup_go.player.fusion import zscore_rows
    from aicup_go.player.tokseq import TokSeqEnsemble

    rows, _, vocab, _ = setup()
    inp = episode(rows)
    a = save(tmp_path, "mean", {**DEFAULTS, **SMALL, "reader": "mean"}, vocab)
    b = save(tmp_path, "set", {**DEFAULTS, **SMALL, "reader": "transformer", "order": "none"},
             vocab)
    cands, qids, sa = player(a).predict(inp)["pub"]
    _, _, sb = player(b).predict(inp)["pub"]
    assert not np.allclose(zscore_rows(sa), zscore_rows(sb))
    monkeypatch.setattr(tokseq, "TokSeqPlayer", lambda c, processes, batch: player(c, batch=batch))
    ens = TokSeqEnsemble([str(a), str(b)], processes=1)
    c2, q2, s = ens.predict(inp)["pub"]
    assert c2 == cands and q2 == qids
    assert np.allclose(s, zscore_rows(sa) + zscore_rows(sb))
    assert len(ens.params()["checkpoint_sha256"]) == 2


def test_ensemble_checks_each_checkpoints_role(tmp_path):
    import json
    from types import SimpleNamespace as NS

    import pytest

    from aicup_go.bench.run import method_registry

    _, _, vocab, _ = setup()
    paths = []
    for i, role in enumerate(("final", "M_A")):
        d = tmp_path / f"run{i}"
        d.mkdir()
        paths.append(str(save(d, "final_model", {**DEFAULTS, **SMALL, "reader": "mean"}, vocab)))
        (d / "summary.json").write_text(json.dumps({"role": role}), encoding="utf-8")
    make = method_registry()["tokseq-ens"]
    with pytest.raises(SystemExit):
        make(NS(params=json.dumps({"checkpoints": paths}), checkpoint=None, role="final"))
    make(NS(params=json.dumps({"checkpoints": paths}), checkpoint=None, role=None))
    with pytest.raises(ValueError):
        make(NS(params=json.dumps({"checkpoints": paths[:1]}), checkpoint=None, role=None))


def test_exam_loss_tells_query_sets_against_reference_means():
    p, refs, d = 4, 3, 8
    base = torch.nn.functional.normalize(torch.eye(d)[:p], dim=-1)
    e = base[:, None, :].expand(p, refs + 5, d).clone()  # every game of a player alike
    loss, acc = exam_loss(e, torch.tensor(10.0), refs)
    assert acc.item() == 1.0 and loss.item() < 0.01
    shuffled = e[torch.tensor([1, 2, 3, 0])]  # queries moved to the wrong reference sets
    e2 = torch.cat([e[:, :refs], shuffled[:, refs:]], dim=1)
    assert exam_loss(e2, torch.tensor(10.0), refs)[1].item() == 0.0
    try:
        exam_loss(e[:, :refs + 4], torch.tensor(10.0), refs)
    except ValueError:
        pass
    else:
        raise AssertionError("too few games must fail")


def test_exam_loss_only_enters_the_config_when_asked(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    run = run_train(tmp_path, monkeypatch, "plain", "--steps", "0")
    cfg = torch.load(run / "final_model.pth", map_location="cpu")["config"]
    assert "loss" not in cfg and "refs" not in cfg  # GE2E runs keep their saved config
    try:
        run_train(tmp_path, monkeypatch, "bad", "--loss", "exam", "--steps", "0")
    except SystemExit as err:
        assert "--games must be" in str(err)
    else:
        raise AssertionError("--loss exam needs --games refs + 5")


def test_exam_loss_trains_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    rows = fixture_rows() * 3  # ten players with six games each (the fixture's games repeated)
    corpus = SimpleNamespace(sgf=[r["sgf_content"] for r in rows], color=[r["color"] for r in rows],
                             player_id=[f"p{i // 6}" for i in range(len(rows))])
    monkeypatch.setattr(tokseq, "load_role",
                        lambda *a, **k: (None, corpus, np.ones(len(rows), dtype=bool)))
    assert tokseq.train(["--name", "exam", "--runs", str(tmp_path / "runs"),
                         "--cache", str(tmp_path / "cache"), "--processes", "1", "--allow-dirty",
                         "--dim", "16", "--heads", "2", "--layers", "1", "--moves", "24",
                         "--players", "3", "--games", "6", "--loss", "exam", "--refs", "1",
                         "--val-players", "0.3", "--vocab-games", "20", "--min-count", "2",
                         "--steps", "4", "--warmup", "2"]) == 0
    (run,) = (tmp_path / "runs").glob("*")
    cfg = torch.load(run / "final_model.pth", map_location="cpu")["config"]
    assert cfg["loss"] == "exam" and cfg["refs"] == 1 and cfg["games"] == 6


def test_mixup_loss_reduces_to_plain_targets_without_mixing():
    p, g, d = 4, 3, 8
    e = torch.nn.functional.normalize(torch.eye(d)[:p], dim=-1)[:, None, :].expand(p, g, d).clone()
    ident = torch.arange(p)
    assert mixup_loss(e, torch.tensor(10.0), torch.ones(p), ident).item() < 0.01
    swapped = torch.tensor([1, 0, 3, 2])
    half = mixup_loss(e, torch.tensor(10.0), torch.full((p,), 0.5), swapped)
    assert 0.6 < half.item() < 0.8  # a half-half mix is told against two centroids: about ln 2


def test_mixup_loo_leaves_the_mixed_game_out_of_every_centroid():
    torch.manual_seed(0)
    p, g, d = 5, 4, 6
    e = torch.nn.functional.normalize(torch.randn(p, g, d), dim=-1)
    lam, perm, scale = torch.rand(p), torch.tensor([2, 0, 4, 1, 3]), torch.tensor(7.0)
    want = 0.0
    for i in range(p):
        for j in range(g):
            m = torch.nn.functional.normalize(lam[i] * e[i, j] + (1 - lam[i]) * e[perm[i], j], dim=0)
            cent = torch.nn.functional.normalize(
                torch.stack([torch.cat([e[k, :j], e[k, j + 1:]]).mean(0) for k in range(p)]), dim=-1)
            logp = torch.log_softmax(scale * cent @ m, dim=0)
            want -= lam[i] * logp[i] + (1 - lam[i]) * logp[perm[i]]
    got = mixup_loss(e, scale, lam, perm, loo=True)
    assert torch.allclose(got, want / (p * g), atol=1e-5)
    plain = mixup_loss(e, scale, lam, perm)
    assert torch.equal(plain, mixup_loss(e, scale, lam, perm, loo=False))
    assert not torch.allclose(plain, got)


def test_mixup_enters_the_config_and_resumes_exactly(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    whole = run_train(tmp_path, monkeypatch, "mixw", "--mixup", "0.4")
    short = run_train(tmp_path, monkeypatch, "mixs", "--mixup", "0.4", "--stop-frac", "0.25")
    resumed = run_train(tmp_path, monkeypatch, "mixr", "--mixup", "0.4",
                        "--resume", str(short / "checkpoint_0.25.pth"))
    a = torch.load(whole / "final_model.pth", map_location="cpu")
    b = torch.load(resumed / "final_model.pth", map_location="cpu")
    assert a["config"]["mixup"] == 0.4
    for key in ("state_dict", "raw_state_dict"):
        for k in a[key]:
            assert torch.equal(a[key][k], b[key][k]), (key, k)
    plain = torch.load(run_train(tmp_path, monkeypatch, "plain2") / "final_model.pth",
                       map_location="cpu")
    assert "mixup" not in plain["config"]
    assert not all(torch.equal(a["state_dict"][k], plain["state_dict"][k]) for k in a["state_dict"])


def test_simulate_handicap_reads_white_as_moving_first():
    rows = fixture_rows()
    sgf = rows[0]["sgf_content"]
    _, bids, _ = mt.raw_table(sgf, "B", False)
    wply, wids, _ = mt.raw_table(sgf, "W", False)
    ply, ids = wply.copy(), wids.copy()
    tokseq.simulate_handicap(ply, ids)
    assert ply.tolist() == (wply - 1).tolist() and ply[0] == 0
    for c in ("I", "R"):
        assert ids[0, mt.COL[c]] == bids[0, mt.COL[c]]  # a first move, as Black's
        assert ids[0, mt.COL[c]] != wids[0, mt.COL[c]]
    phase = 2 + np.minimum(ply // mt.PHASE_PLIES, mt.PHASES - 1)
    assert ids[:, mt.COL["phase"]].tolist() == phase.tolist()
    keep = [mt.COL[f] for f in mt.FIELDS if f not in ("phase",)]
    assert np.array_equal(ids[1:, keep], wids[1:, keep])
    assert np.array_equal(ids[0, [mt.COL[f] for f in mt.FIELDS if f not in ("phase", "I", "R")]],
                          wids[0, [mt.COL[f] for f in mt.FIELDS if f not in ("phase", "I", "R")]])


def test_handicap_sim_reads_white_games_only(tmp_path):
    rows, _, vocab, _ = setup()
    cfg = {**DEFAULTS, **SMALL, "reader": "transformer", "order": "keep"}
    plain = player(save(tmp_path, "plain", cfg, vocab))
    sim = player(save(tmp_path, "sim", {**cfg, "handicap_sim": True}, vocab))
    sgf = rows[0]["sgf_content"]
    plain._embed_games([(sgf, "B"), (sgf, "W")])
    sim._embed_games([(sgf, "B"), (sgf, "W")])
    assert np.allclose(plain.cache[(sgf, "B")], sim.cache[(sgf, "B")])
    assert not np.allclose(plain.cache[(sgf, "W")], sim.cache[(sgf, "W")])


def test_handicap_sim_trains_and_refuses_opponent_moves(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    rows = fixture_rows()
    monkeypatch.setattr(tokseq, "load_role", fake_role(rows, colors=["W", "B"] * (len(rows) // 2)))
    assert tokseq.train(["--name", "hs", "--runs", str(tmp_path / "runs"),
                         "--cache", str(tmp_path / "cache"), "--processes", "1", "--allow-dirty",
                         "--dim", "16", "--heads", "2", "--layers", "1", "--moves", "24",
                         "--players", "3", "--games", "2", "--val-players", "0.3",
                         "--vocab-games", "20", "--min-count", "2", "--steps", "4",
                         "--warmup", "2", "--handicap-sim"]) == 0
    (run,) = (tmp_path / "runs").glob("*")
    assert torch.load(run / "final_model.pth", map_location="cpu")["config"]["handicap_sim"]
    try:
        run_train(tmp_path, monkeypatch, "hsopp", "--handicap-sim", "--opp", "1", "--steps", "0")
    except SystemExit as err:
        assert "--opp 0" in str(err)
    else:
        raise AssertionError("--handicap-sim with --opp 1 must fail")


def test_pool_lr_scores_are_deterministic_and_ids_only_label(tmp_path):
    rows, _, vocab, _ = setup()
    cfg = {**DEFAULTS, **SMALL, "reader": "transformer", "order": "keep"}
    paths = [str(save(tmp_path, f"m{i}", {**cfg, "dim": 16 + 8 * i}, vocab)) for i in range(2)]
    inp = episode(rows)
    m = tokseq.TokSeqPoolLR(paths, C=10.0, processes=1)
    cands, qids, s = m.predict(inp)["pub"]
    assert cands == ["p0", "p1", "p2", "p3"] and qids == ["pub_q_0"] and s.shape == (1, 4)
    assert np.all(s <= 0)  # summed log probabilities
    again = tokseq.TokSeqPoolLR(paths, C=10.0, processes=1).predict(inp)["pub"][2]
    assert np.array_equal(s, again)
    rename = {"p0": "z9", "p1": "a1", "p2": "m5", "p3": "b2"}
    inp2 = EpisodeInput(inp.questions, {"pub": [CandidateGame(g.game_id, rename[g.player_id],
                                                              g.sgf, g.color)
                                                for g in inp.candidates["pub"]]})
    c2, _, s2 = tokseq.TokSeqPoolLR(paths, C=10.0, processes=1).predict(inp2)["pub"]
    by_new = dict(zip(c2, s2[0]))
    assert np.allclose([by_new[rename[c]] for c in cands], s[0], atol=1e-9)


# ---- same-level draws, colour-hard exam draws, phase weights ---------------------------------

def old_draw(corpus, groups, cols, cfg, rng):
    """The plain draw without the new options (a copy of the earlier Batches.batch loop)."""
    p, g, k = min(cfg["players"], len(groups)), cfg["games"], cfg["moves"]
    sizes = np.diff(corpus.offsets)
    tok = np.zeros((p, g, k, len(cols)), np.int64)
    for i, j in enumerate(rng.choice(len(groups), p, replace=False)):
        for gi, r in enumerate(rng.choice(groups[j], g, replace=False)):
            n = int(sizes[r])
            start = int(rng.integers(0, n - k + 1)) if n > k else 0
            tok[i, gi] = window(corpus, int(r), cols, k, start)[0]
    return tok


def test_flags_off_draw_the_old_batches():
    _, _, _, corpus = setup()
    cfg = {**DEFAULTS, **SMALL}
    groups = [np.arange(i, 20, 5) for i in range(5)]
    cols = columns(cfg)
    for seed in range(3):
        new = Batches(corpus, groups, cols, cfg, same_level=0.0, colour_hard=0.0,
                      level_rng=np.random.default_rng(9), colour_rng=np.random.default_rng(9))
        b = new.batch(np.random.default_rng(seed))
        assert np.array_equal(b["tok"].numpy(), old_draw(corpus, groups, cols, cfg,
                                                         np.random.default_rng(seed)))


def test_same_level_steps_draw_one_level():
    _, _, _, corpus = setup()
    cfg = {**DEFAULTS, **SMALL, "players": 3}
    groups = [np.array([i, (i + 10) % 20]) for i in range(10)]
    levels = np.array([0, 0, 0, 0, 4, 4, 4, 7, 7, 9])
    data = Batches(corpus, groups, columns(cfg), cfg, same_level=1.0, levels=levels,
                   level_rng=np.random.default_rng(1))
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(40):
        data.batch(rng)
        lv = sorted(int(levels[j]) for j, _ in data.last)
        assert len({j for j, _ in data.last}) == 3
        if lv[0] in (0, 4):  # levels with >= 3 players: all three from it
            assert lv[0] == lv[-1]
        else:  # too few: filled from the nearest levels (lower first on a tie)
            assert max(lv) - min(lv) <= 5
        seen.add(lv[0])
    assert {0, 4} <= seen  # drawn in proportion to the players, so both big levels come up


def test_colour_hard_queries_one_colour_and_few_of_it_among_references():
    _, _, _, corpus = setup()
    refs, cfg = 4, {**DEFAULTS, **SMALL, "players": 2, "games": 9}
    white = np.array([i % 2 for i in range(20)], dtype=np.int8)  # 10 Black, 10 White games
    groups = [np.arange(10), np.arange(10, 20), np.array([0, 2, 4, 6, 8, 1, 3, 5, 10])]
    data = Batches(corpus, groups, columns(cfg), cfg, colour_hard=1.0, white=white,
                   colour_rng=np.random.default_rng(2), refs=refs)
    rng = np.random.default_rng(0)
    hard = 0
    for _ in range(30):
        data.batch(rng)
        for j, picks in data.last:
            assert len(set(picks.tolist())) == 9 and set(picks.tolist()) <= set(groups[j].tolist())
            q = white[picks[refs:]]
            if j < 2:  # five of each colour: always feasible
                assert len(set(q.tolist())) == 1 and (white[picks[:refs]] == q[0]).sum() <= 3
                hard += 1
    assert hard > 0
    # a player with too few games of a colour falls back to the plain draw (still 9 games)
    assert data.hard_colour_games(2) is None or len(data.hard_colour_games(2)) == 9


def test_phase_weight_starts_as_the_mean_and_weights_the_phases(tmp_path):
    _, _, vocab, corpus = setup()
    plain = {**DEFAULTS, **SMALL, "reader": "mean"}
    cfg = {**plain, "phase_weight": 1}
    a, b = net_of(plain, vocab).eval(), net_of(cfg, vocab).eval()
    tok, ply, mask, own = (torch.from_numpy(x)[None] for x in window(corpus, 0, columns(cfg), 24, 0))
    with torch.no_grad():
        assert torch.allclose(a(tok, ply, mask, own), b(tok, ply, mask, own), atol=1e-6)
    pa, pb = save(tmp_path, "plain", plain, vocab), save(tmp_path, "phase", cfg, vocab)
    va = player(pa).vectors([(corpus.ply[:300], corpus.ids[:300])])[0]
    vb = player(pb).vectors([(corpus.ply[:300], corpus.ids[:300])])[0]
    assert np.allclose(va, vb, atol=1e-6)
    # a weight on one phase moves the vector towards that phase's moves, chunks summed as w * t
    ck = torch.load(pb, map_location="cpu")
    w = torch.zeros_like(ck["state_dict"]["phase_w"])
    ph = int(corpus.ids[0, mt.COL["phase"]])
    w[ph] = 3.0
    ck["state_dict"]["phase_w"] = w
    torch.save(ck, pb)
    m = player(pb)
    got = m.vectors([(corpus.ply[:300], corpus.ids[:300])])[0]
    with torch.no_grad():
        t = m.model.outputs(*(torch.from_numpy(x)[None] for x in window(
            Corpus.build([(corpus.ply[:300], corpus.ids[:300])]), 0, m.cols, 300, 0)[:3])).double()[0]
    wt = np.exp(w.double().numpy()[corpus.ids[:300, mt.COL["phase"]].astype(np.int64)])
    want = (t.numpy() * wt[:, None]).sum(0) / wt.sum()
    assert np.allclose(got, want / np.linalg.norm(want), atol=1e-6) and not np.allclose(got, vb)


def test_new_flags_train_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    rows = fixture_rows() * 3
    corpus = SimpleNamespace(sgf=[r["sgf_content"] for r in rows], color=[r["color"] for r in rows],
                             player_id=[f"p{i // 6}" for i in range(len(rows))],
                             level=[("1D", "3D", "5D")[(i // 6) % 3] for i in range(len(rows))])
    monkeypatch.setattr(tokseq, "load_role",
                        lambda *a, **k: (None, corpus, np.ones(len(rows), dtype=bool)))
    for reader, extra in (("mean", ["--phase-weight", "1"]), ("transformer", ["--order", "rel"])):
        out = tmp_path / reader
        assert tokseq.train(["--name", "e0203", "--runs", str(out / "runs"),
                             "--cache", str(tmp_path / "cache"), "--processes", "1",
                             "--allow-dirty", "--reader", reader, "--dim", "16", "--heads", "2",
                             "--layers", "1", "--moves", "24", "--players", "3", "--games", "6",
                             "--loss", "exam", "--refs", "1", "--mixup", "0.4",
                             "--same-level", "0.5", "--colour-hard", "0.5",
                             "--val-players", "0.3", "--vocab-games", "20", "--min-count", "2",
                             "--steps", "4", "--warmup", "2", *extra]) == 0
        (run,) = (out / "runs").glob("*")
        cfg = torch.load(run / "final_model.pth", map_location="cpu")["config"]
        assert cfg["same_level"] == 0.5 and cfg["colour_hard"] == 0.5
        assert cfg.get("phase_weight", 0) == (1 if reader == "mean" else 0)
    try:
        tokseq.train(["--name", "bad", "--runs", str(tmp_path / "bad"), "--cache",
                      str(tmp_path / "cache"), "--processes", "1", "--allow-dirty",
                      "--colour-hard", "0.5", "--steps", "0"])
    except SystemExit as err:
        assert "--loss exam" in str(err)
    else:
        raise AssertionError("--colour-hard needs the exam shape")
