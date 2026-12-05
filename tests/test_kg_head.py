"""K-head: the heads, padding, the game features and the player choice (no KataGo)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aicup_go.player.kg_head import (
    FEAT,
    WIDTH,
    AvgHead,
    KHeadMember,
    MoveHead,
    Moves,
    arc_loss,
    choose_players,
    draw_more,
    game_average,
    merge,
    ridge_loss,
    train,
)


def test_move_head_ignores_padding():
    torch.manual_seed(0)
    net = MoveHead(torch.zeros(FEAT), torch.ones(FEAT), hidden=32, dim=8).eval()
    x = torch.randn(1, 5, FEAT)
    ply = torch.tensor([[0, 2, 64, 100, 200]])
    one = net(x, ply, torch.ones(1, 5, dtype=torch.bool))
    xp = torch.cat([x, torch.randn(1, 3, FEAT)], dim=1)
    pp = torch.cat([ply, torch.tensor([[7, 8, 9]])], dim=1)
    mask = torch.tensor([[True] * 5 + [False] * 3])
    two = net(xp, pp, mask)
    assert torch.allclose(one, two, atol=1e-6)
    assert torch.allclose(one.norm(dim=-1), torch.ones(1))
    empty = net(torch.zeros(1, 1, FEAT), torch.zeros(1, 1, dtype=torch.long),
                torch.zeros(1, 1, dtype=torch.bool))
    assert torch.isfinite(empty).all()


def test_avg_head_shape():
    net = AvgHead(torch.zeros(4 * WIDTH), torch.ones(4 * WIDTH), hidden=16, dim=8)
    v = net(torch.randn(3, 4 * WIDTH))
    assert v.shape == (3, 8)
    assert torch.allclose(v.norm(dim=-1), torch.ones(3))


def test_game_average_matches_kg_lr_parts():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(6, FEAT)).astype(np.float32)
    ply = np.array([1, 30, 59, 60, 159, 160])
    g = game_average(x, ply)
    assert np.allclose(g[:WIDTH], x[:3, :WIDTH].mean(0))
    assert np.allclose(g[WIDTH:2 * WIDTH], x[3:5, :WIDTH].mean(0))
    assert np.allclose(g[2 * WIDTH:3 * WIDTH], x[:3, WIDTH:].mean(0))
    assert np.allclose(g[3 * WIDTH:], x[3:5, WIDTH:].mean(0))
    assert not game_average(x[:0], ply[:0]).any()


def test_choose_players_deterministic():
    ids = [f"p{i % 7}" for i in range(140)]
    corpus = SimpleNamespace(player_id=ids)
    mask = np.ones(140, bool)
    mask[::13] = False
    a = choose_players(corpus, mask, 16, 4, 2, 0)
    b = choose_players(corpus, mask, 16, 4, 2, 0)
    assert len(a[0]) == 4 and len(a[1]) == 2
    for x, y in zip(a[0] + a[1], b[0] + b[1]):
        assert np.array_equal(x, y)
        assert len({ids[r] for r in x}) == 1 and len(x) == 16 and mask[x].all()
    who = [ids[g[0]] for g in a[0] + a[1]]
    assert len(set(who)) == 6


def test_choose_players_extra_keeps_the_base():
    ids = [f"p{i % 12}" for i in range(240)]
    corpus = SimpleNamespace(player_id=ids)
    mask = np.ones(240, bool)
    tr, va = choose_players(corpus, mask, 16, 4, 2, 0)
    tr3, va3 = choose_players(corpus, mask, 16, 4, 2, 0, extra=3)
    assert len(tr3) == 7 and len(va3) == 2
    for x, y in zip(tr + va, tr3[:4] + va3):
        assert np.array_equal(x, y)
    base = {ids[g[0]] for g in tr + va}
    more = {ids[g[0]] for g in tr3[4:]}
    assert len(more) == 3 and not base & more
    assert len(choose_players(corpus, mask, 16, 4, 2, 0, extra=-1)[0]) == 4 + 6
    with pytest.raises(ValueError):
        choose_players(corpus, mask, 16, 4, 2, 0, extra=7)


def _moves_dir(d, players, val, games, seed, extra=None, v0=0):
    """A fake extract dir: player p's game g has (p + g) % 3 + 1 moves of value v0 + 100 p + g."""
    d.mkdir()
    n = players + val
    counts = [(p + g) % 3 + 1 for p in range(n) for g in range(games)]
    vals = [v0 + 100 * p + g for p in range(n) for g in range(games)]
    moves = np.repeat(np.array(vals, np.float16)[:, None], 4, axis=1)
    moves = np.repeat(moves, counts, axis=0)
    np.save(d / "moves.npy", moves)
    np.save(d / "ply.npy", np.arange(len(moves), dtype=np.int16))
    np.save(d / "offsets.npy", np.concatenate([[0], np.cumsum(counts)]).astype(np.int64))
    np.save(d / "avg.npy", np.array(vals, np.float32)[:, None].repeat(2, axis=1))
    np.save(d / "group.npy", np.repeat(np.arange(n), games))
    meta = {"role": "M_A", "mask_sha256": "x", "players": players, "val": val, "games": games,
            "seed": seed, "moves": len(moves), "reader": {"maxply": 250}, "state": {}}
    if extra is not None:
        meta.update({"extra": players, "only_extra": True, "base_players": extra[0],
                     "base_val": extra[1]})
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def test_merge_puts_the_extra_players_between_training_and_validation(tmp_path):
    _moves_dir(tmp_path / "base", 3, 2, 4, 0)
    _moves_dir(tmp_path / "extra", 2, 0, 4, 0, extra=(3, 2), v0=1000)
    out = tmp_path / "out"
    merge(["--base", str(tmp_path / "base"), "--extra", str(tmp_path / "extra"),
           "--out", str(out)])
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert (meta["players"], meta["val"]) == (5, 2)
    off, group = np.load(out / "offsets.npy"), np.load(out / "group.npy")
    moves, avg = np.load(out / "moves.npy"), np.load(out / "avg.npy")
    # merged player -> (dir, player there): base 0..2, extra 0..1, base val 3..4
    src = [(0, 0), (0, 1), (0, 2), (1000, 0), (1000, 1), (0, 3), (0, 4)]
    assert list(group) == [p for p in range(7) for _ in range(4)]
    for p, (v0, q) in enumerate(src):
        for g in range(4):
            i = 4 * p + g
            rows = moves[off[i]:off[i + 1], 0]
            assert len(rows) == (q + g) % 3 + 1 and (rows == v0 + 100 * q + g).all()
            assert avg[i, 0] == v0 + 100 * q + g
    assert len(np.load(out / "ply.npy")) == off[-1] == len(moves)
    _moves_dir(tmp_path / "other", 2, 0, 4, 1, extra=(3, 2))
    with pytest.raises(SystemExit):
        merge(["--base", str(tmp_path / "base"), "--extra", str(tmp_path / "other"),
               "--out", str(tmp_path / "out2")])


def _long_moves_dir(d, players=3, games=4, length=50):
    d.mkdir()
    n = players * games
    x = np.zeros((n * length, FEAT), np.float16)
    x[:, 0] = np.tile(np.arange(length), n)
    np.save(d / "moves.npy", x)
    np.save(d / "ply.npy", np.tile(np.arange(length) * 2, n).astype(np.int16))
    np.save(d / "offsets.npy", np.arange(0, n * length + 1, length).astype(np.int64))
    np.save(d / "avg.npy", np.zeros((n, 2), np.float32))
    np.save(d / "group.npy", np.repeat(np.arange(players), games))
    meta = {"role": "M_A", "mask_sha256": "x", "players": players - 1, "val": 1, "games": games,
            "seed": 0, "moves": n * length, "reader": {"maxply": 250}, "state": {}}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def test_moves_crop_draws_random_subsets_in_training_only(tmp_path):
    _long_moves_dir(tmp_path / "m")
    data = Moves(tmp_path / "m", torch.device("cpu"), 128)
    gids = np.arange(6)
    x, _, mk = data.padded(gids, np.random.default_rng(0))
    assert (mk.sum(1) == 50).all()  # no crop: the whole game (cap 128 never binds here)
    data.crop = (5, 10)
    x, ply, mk = data.padded(gids, np.random.default_rng(0))
    n = mk.sum(1)
    assert ((n >= 5) & (n <= 10)).all()
    for i in range(len(gids)):
        idx = x[i, :n[i], 0].float().numpy()
        assert (np.diff(idx) > 0).all() and (ply[i, :n[i]].numpy() == 2 * idx).all()
    x2, _, mk2 = data.padded(gids, np.random.default_rng(0))
    assert torch.equal(x, x2) and torch.equal(mk, mk2)
    _, _, mk3 = data.padded(gids, None)  # inference reads the whole game
    assert (mk3.sum(1) == 50).all()


def test_tta_vector_is_deterministic_and_whole_game_when_subsets_cover_it():
    torch.manual_seed(0)
    net = MoveHead(torch.zeros(FEAT), torch.ones(FEAT)).eval()
    x = np.random.default_rng(1).normal(size=(40, FEAT)).astype(np.float32)
    ply = np.arange(40) * 2
    me = SimpleNamespace(device="cpu")
    cfg = {"cap": 128, "tta": [4, 10, 20]}
    with torch.no_grad():
        a = KHeadMember._tta(me, net, cfg, x, ply, ("(;sgf)", "B"))
        b = KHeadMember._tta(me, net, cfg, x, ply, ("(;sgf)", "B"))
        c = KHeadMember._tta(me, net, cfg, x, ply, ("(;other)", "B"))
        full = KHeadMember._tta(me, net, {"cap": 128, "tta": [3, 40, 40]}, x, ply, ("s", "W"))
        whole = net(torch.from_numpy(x.astype(np.float16))[None], torch.from_numpy(ply)[None],
                    torch.ones(1, 40, dtype=torch.bool))[0].double().numpy()
    assert np.array_equal(a, b) and not np.allclose(a, c)
    assert abs(np.linalg.norm(a) - 1) < 1e-9
    assert np.allclose(full, whole / np.linalg.norm(whole), atol=1e-6)


def test_embed_keeps_the_tta_vector_and_each_head_its_own():
    """Each head keeps its own vector: the previous head's whole-game vector does not overwrite tta's."""
    torch.manual_seed(0)
    nets = [MoveHead(torch.zeros(FEAT), torch.ones(FEAT)).eval() for _ in range(2)]
    cfg = {"head": "move", "dim": nets[0].out.out_features, "cap": 128}
    x = np.random.default_rng(2).normal(size=(30, FEAT)).astype(np.float32)
    ply = np.arange(30) * 2
    jobs = [("(;a)", "B"), ("(;b)", "W")]

    def games(todo):
        for gi, _ in enumerate(todo):
            yield gi, x + gi, ply

    me = KHeadMember.__new__(KHeadMember)
    me.device = "cpu"
    me.heads = {"a": (cfg, nets[0]), "b": (cfg, nets[1]),
                "a-tta": ({**cfg, "tta": [3, 5, 10]}, nets[0])}
    me.extras = {}
    me.reader = SimpleNamespace(iter_games=games)
    me.cache = {n: {} for n in me.heads}
    me.embed(jobs)
    todo = sorted(jobs)
    with torch.no_grad():
        for gi, job in enumerate(todo):
            want = KHeadMember._tta(me, nets[0], me.heads["a-tta"][0], x + gi, ply, job)
            assert np.array_equal(me.cache["a-tta"][job], want)
            assert not np.allclose(me.cache["a-tta"][job], me.cache["b"][job])
            assert not np.allclose(me.cache["a"][job], me.cache["b"][job])


def test_arc_loss_margin_zero_is_cosine_ce_and_a_margin_lowers_the_own_class():
    g = torch.Generator().manual_seed(0)
    e = torch.nn.functional.normalize(torch.randn(12, 8, generator=g), dim=-1)
    centers = torch.randn(5, 8, generator=g)
    labels = torch.arange(12) % 5
    cos = e @ torch.nn.functional.normalize(centers, dim=-1).T
    want = torch.nn.functional.cross_entropy(16 * cos, labels)
    assert torch.allclose(arc_loss(e, labels, centers, 16.0, 0.0), want)
    assert arc_loss(e, labels, centers, 16.0, 0.1) > want
    # cos(theta + m) by hand for a row, and no NaN when a game sits on its centre
    m, i = 0.1, 3
    theta = torch.arccos(cos[i, labels[i]])
    logits = (16 * cos[i]).clone()
    logits[labels[i]] = 16 * torch.cos(theta + m)
    one = torch.nn.functional.cross_entropy(logits[None], labels[i:i + 1])
    assert torch.allclose(arc_loss(e[i:i + 1], labels[i:i + 1], centers, 16.0, m), one, atol=1e-6)
    c = centers.clone().requires_grad_(True)
    e0 = torch.nn.functional.normalize(centers[labels], dim=-1).requires_grad_(True)
    arc_loss(e0, labels, c, 16.0, m).backward()
    assert torch.isfinite(e0.grad).all() and torch.isfinite(c.grad).all()


def test_ridge_loss_matches_numpy_and_reaches_both_sides():
    rng = np.random.default_rng(1)
    p, refs, d = 4, 3, 6
    e = torch.tensor(rng.normal(size=(p, refs + 5, d)), dtype=torch.float32, requires_grad=True)
    loss = ridge_loss(e, refs)
    x = e.detach().numpy()[:, :refs].reshape(p * refs, d).astype(np.float64)
    mu, sd = x.mean(0), x.std(0) + 1e-6
    xs = (x - mu) / sd
    q = (e.detach().numpy()[:, refs:].astype(np.float64) - mu) / sd
    y = np.eye(p)[np.repeat(np.arange(p), refs)]
    n = len(xs)
    w = np.linalg.solve(xs.T @ xs / n + np.eye(d), xs.T @ y / n)
    z = 10 * (q @ w)
    total = 0.0
    for k in (1, 2, 3, 5):
        s = z[:, :k].sum(1)
        s = s - s.max(1, keepdims=True)
        total += -(s[np.arange(p), np.arange(p)] - np.log(np.exp(s).sum(1))).sum()
    assert abs(loss.item() - total / (4 * p)) < 1e-4
    loss.backward()
    assert e.grad[:, :refs].abs().sum() > 0 and e.grad[:, refs:].abs().sum() > 0


def _train_moves_dir(d, players=5, games=8, length=12):
    d.mkdir()
    rng = np.random.default_rng(3)
    n = players * games
    np.save(d / "moves.npy", rng.normal(size=(n * length, FEAT)).astype(np.float16))
    np.save(d / "ply.npy", np.tile(np.arange(length) * 2, n).astype(np.int16))
    np.save(d / "offsets.npy", np.arange(0, n * length + 1, length).astype(np.int64))
    np.save(d / "avg.npy", rng.normal(size=(n, 4 * WIDTH)).astype(np.float32))
    np.save(d / "group.npy", np.repeat(np.arange(players), games))
    meta = {"role": "M_A", "mask_sha256": "x", "players": players - 1, "val": 1, "games": games,
            "seed": 0, "moves": n * length, "reader": {"maxply": 250}, "state": {}}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def test_train_with_the_extra_losses_and_without_them(tmp_path, monkeypatch):
    """--arc and --ridge train and log; off (--ridge 0) is the plain training."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    _train_moves_dir(tmp_path / "m")
    base = ["--moves", str(tmp_path / "m"), "--allow-dirty", "--steps", "3", "--warmup", "1",
            "--save-steps", "3", "--players", "3", "--refs", "2", "--cap", "16", "--dim", "8",
            "--hidden", "16"]

    def run(name, *extra):
        out = tmp_path / name
        assert train([*base, "--runs", str(out), "--name", name, *extra]) == 0
        (r,) = out.glob("*")
        return r, torch.load(r / "step3.pth", weights_only=False)["state_dict"]

    _, plain = run("plain")
    _, zero = run("zero", "--ridge", "0")
    assert plain.keys() == zero.keys() and all(torch.equal(plain[k], zero[k]) for k in plain)
    r, both = run("both", "--arc", "0.25,16,0.1,2", "--ridge", "0.5")
    assert both.keys() == plain.keys()
    assert not all(torch.equal(plain[k], both[k]) for k in plain)
    _, again = run("again", "--arc", "0.25,16,0.1,2", "--ridge", "0.5")
    assert all(torch.equal(both[k], again[k]) for k in both)  # repeats bit for bit
    hist = json.loads((r / "summary.json").read_text(encoding="utf-8"))["history"]
    assert {"arc", "ridge"} <= hist[-1].keys() and np.isfinite([hist[-1]["arc"], hist[-1]["ridge"]]).all()
    with pytest.raises(SystemExit):
        train([*base, "--runs", str(tmp_path / "bad"), "--arc", "0.25,16"])


def test_temporal_head_ignores_padding_and_reads_the_order_only_with_positions():
    """The temporal layers keep padding out, a game without a move stays finite, and only the
    ply position (``tpos``) makes the order matter."""
    torch.manual_seed(0)
    x = torch.randn(1, 5, FEAT)
    ply = torch.tensor([[0, 12, 64, 100, 200]])
    perm = torch.tensor([3, 0, 4, 1, 2])
    full = torch.ones(1, 5, dtype=torch.bool)
    for tpos in (True, False):
        net = MoveHead(torch.zeros(FEAT), torch.ones(FEAT), hidden=32, dim=8, temporal=2,
                       tpos=tpos).eval()
        one = net(x, ply, full)
        xp = torch.cat([x, torch.randn(1, 3, FEAT)], dim=1)
        pp = torch.cat([ply, torch.tensor([[7, 8, 9]])], dim=1)
        two = net(xp, pp, torch.tensor([[True] * 5 + [False] * 3]))
        assert torch.allclose(one, two, atol=1e-6)
        empty = net(torch.zeros(1, 1, FEAT), torch.zeros(1, 1, dtype=torch.long),
                    torch.zeros(1, 1, dtype=torch.bool))
        assert torch.isfinite(empty).all()
        # the same moves with their bucket kept, the slots (exact plies) swapped within a bucket
        same_bucket = net(x[:, perm], ply, full)
        if tpos:
            assert not torch.allclose(one, same_bucket, atol=1e-4)
    # without tpos the layers see a set: moving each move with its own ply changes nothing
    net = MoveHead(torch.zeros(FEAT), torch.ones(FEAT), hidden=32, dim=8, temporal=2,
                   tpos=False).eval()
    assert torch.allclose(net(x, ply, full), net(x[:, perm], ply[:, perm], full), atol=1e-5)


def test_temporal_zero_is_the_old_head():
    """``temporal`` 0 builds the same parameters as before (every earlier checkpoint loads)."""
    torch.manual_seed(0)
    old = MoveHead(torch.zeros(FEAT), torch.ones(FEAT), hidden=32, dim=8)
    new = MoveHead(torch.zeros(FEAT), torch.ones(FEAT), hidden=32, dim=8, temporal=0)
    assert old.state_dict().keys() == new.state_dict().keys()


def test_train_temporal_repeats_bit_for_bit(tmp_path, monkeypatch):
    """--temporal trains, saves its settings in the config and repeats bit for bit."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    _train_moves_dir(tmp_path / "m")
    base = ["--moves", str(tmp_path / "m"), "--allow-dirty", "--steps", "3", "--warmup", "1",
            "--save-steps", "3", "--players", "3", "--refs", "2", "--cap", "16", "--dim", "8",
            "--hidden", "16", "--temporal", "2"]

    def run(name, *extra):
        out = tmp_path / name
        assert train([*base, "--runs", str(out), "--name", name, *extra]) == 0
        (r,) = out.glob("*")
        return torch.load(r / "step3.pth", weights_only=False)

    a, b = run("a"), run("b")
    assert a["config"]["temporal"] == 2 and a["config"]["tpos"] is True
    assert all(torch.equal(a["state_dict"][k], b["state_dict"][k]) for k in a["state_dict"])
    c = run("c", "--no-tpos")
    assert c["config"]["tpos"] is False and "pos.weight" not in c["state_dict"]


def test_draw_more_is_disjoint_deterministic_and_short_when_few_are_left():
    """More games per player, none of the used ones; a player short of games gets all."""
    rows = [np.arange(0, 40), np.arange(100, 120), np.arange(200, 216)]
    used = [np.arange(0, 16), np.arange(100, 116), np.arange(200, 216)]
    a = draw_more(rows, used, 16, seed=0)
    assert [len(x) for x in a] == [16, 4, 0]
    for x, u in zip(a, used):
        assert not set(x) & set(u) and (np.diff(x) > 0).all()
    b = draw_more(rows, used, 16, seed=0)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(draw_more(rows, used, 16, seed=1)[0], a[0])


def test_a_second_draw_keeps_the_first_and_uses_its_own_stream():
    """A draw beyond a first one (label kgh-more2) leaves the used and the first draw out;
    the first draw itself is unchanged (the default label)."""
    rows = [np.arange(0, 60), np.arange(100, 130)]
    used = [np.arange(0, 16), np.arange(100, 116)]
    first = draw_more(rows, used, 16, seed=0)
    assert all(np.array_equal(x, y) for x, y in zip(first, draw_more(rows, used, 16, seed=0,
                                                                      label="kgh-more")))
    both = [np.union1d(u, f) for u, f in zip(used, first)]
    second = draw_more(rows, both, 16, seed=0, label="kgh-more2")
    assert [len(x) for x in second] == [16, 0]
    assert not set(second[0]) & set(both[0])
    assert not np.array_equal(draw_more(rows, used, 16, seed=0, label="kgh-more2")[0], first[0])


def test_moves_with_two_more_dirs(tmp_path, monkeypatch):
    """--more-moves DIR1,DIR2 appends both dirs' games (DIR2 drawn after DIR1); a second
    dir alone, or in the wrong order, is refused; one dir is the old behaviour."""
    _train_moves_dir(tmp_path / "b")
    _more_dir(tmp_path / "b", tmp_path / "m1", [3, 0, 2, 5])
    _more_dir(tmp_path / "b", tmp_path / "m2", [1, 2, 0, 4], seed=8)
    meta = json.loads((tmp_path / "m2" / "meta.json").read_text(encoding="utf-8"))
    meta["after"] = str(tmp_path / "m1")
    (tmp_path / "m2" / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    one = Moves(tmp_path / "b", torch.device("cpu"), 16, more=tmp_path / "m1")
    one_list = Moves(tmp_path / "b", torch.device("cpu"), 16, more=[tmp_path / "m1"])
    assert one.meta == one_list.meta and torch.equal(one.x, one_list.x)
    two = Moves(tmp_path / "b", torch.device("cpu"), 16, more=[tmp_path / "m1", tmp_path / "m2"])
    assert [len(g) for g in two.games] == [12, 10, 10, 17, 8]
    assert torch.equal(two.x[:len(one.x)], one.x)
    for bad in ([tmp_path / "m2"], [tmp_path / "m2", tmp_path / "m1"]):
        with pytest.raises(SystemExit):
            Moves(tmp_path / "b", torch.device("cpu"), 16, more=bad)
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    out = tmp_path / "run"
    assert train(["--moves", str(tmp_path / "b"), "--allow-dirty", "--steps", "2", "--warmup", "1",
                  "--save-steps", "2", "--players", "3", "--refs", "2", "--cap", "16", "--dim",
                  "8", "--hidden", "16", "--host-moves", "--runs", str(out), "--more-moves",
                  f"{tmp_path / 'm1'},{tmp_path / 'm2'}"]) == 0


def test_host_moves_train_the_same_head(tmp_path, monkeypatch):
    """--host-moves keeps the moves in host memory; the head is the same bit for bit."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    _train_moves_dir(tmp_path / "m")
    base = ["--moves", str(tmp_path / "m"), "--allow-dirty", "--steps", "3", "--warmup", "1",
            "--save-steps", "3", "--players", "3", "--refs", "2", "--cap", "16", "--dim", "8",
            "--hidden", "16", "--crop", "2,6"]

    def run(name, *extra):
        out = tmp_path / name
        assert train([*base, "--runs", str(out), "--name", name, *extra]) == 0
        (r,) = out.glob("*")
        return torch.load(r / "step3.pth", weights_only=False)["state_dict"]

    a, b = run("dev"), run("host", "--host-moves")
    assert all(torch.equal(a[k], b[k]) for k in a)


def _more_dir(base, d, counts, seed=7):
    """A fake ``kg_head more`` dir of ``base``: ``counts[p]`` more games for training player p."""
    mb = json.loads((base / "meta.json").read_text(encoding="utf-8"))
    d.mkdir()
    group = np.repeat(np.arange(len(counts)), counts)
    n = len(group)
    rng = np.random.default_rng(seed)
    np.save(d / "moves.npy", rng.normal(size=(n * 12, FEAT)).astype(np.float16))
    np.save(d / "ply.npy", np.tile(np.arange(12) * 2, n).astype(np.int16))
    np.save(d / "offsets.npy", np.arange(0, n * 12 + 1, 12).astype(np.int64))
    np.save(d / "avg.npy", rng.normal(size=(n, 4 * WIDTH)).astype(np.float32))
    np.save(d / "group.npy", group)
    meta = {k: mb[k] for k in ("role", "mask_sha256", "seed", "reader")}
    meta.update({"players": mb["players"], "val": 0, "more": max(counts), "base": str(base),
                 "games_drawn": n, "players_short": 0, "state": {}})
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def test_moves_with_more_games_stats_and_lists(tmp_path):
    """Without a more dir the stats are the old formula's bit for bit; with one, each
    training player's list gets its more games (``take`` keeps a seeded subset) and the stats
    leave the validation player out."""
    _train_moves_dir(tmp_path / "b")
    base = Moves(tmp_path / "b", torch.device("cpu"), 16)
    mu, _sd, amu, _asd = base.stats()
    last = int(base.games[base.train[-1]][-1]) + 1  # the old formula
    x = base.x[:int(base.off[last])].double()
    assert torch.equal(mu, x.sum(0) / len(x))
    assert torch.equal(amu, base.avg[:last].double().mean(0))
    _more_dir(tmp_path / "b", tmp_path / "m", [3, 0, 2, 5])
    m = Moves(tmp_path / "b", torch.device("cpu"), 16, more=tmp_path / "m")
    assert [len(g) for g in m.games] == [11, 8, 10, 13, 8]
    assert all((g[:8] < 40).all() for g in m.games[:4]) and (m.games[4] < 40).all()
    mu2 = m.stats()[0]
    xs = torch.cat([base.x[:int(base.off[last])], m.x[int(base.off[-1]):]]).double()
    assert torch.allclose(mu2, xs.sum(0) / len(xs))
    t = Moves(tmp_path / "b", torch.device("cpu"), 16, more=tmp_path / "m", take=2, seed=0)
    assert [len(g) for g in t.games] == [10, 8, 10, 10, 8]


def test_train_with_an_empty_more_dir_is_the_plain_head(tmp_path, monkeypatch):
    """A more dir with no games adds nothing: the same head bit for bit."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    _train_moves_dir(tmp_path / "b")
    _more_dir(tmp_path / "b", tmp_path / "m0", [0, 0, 0, 0])
    _more_dir(tmp_path / "b", tmp_path / "m", [4, 4, 4, 4])
    base = ["--moves", str(tmp_path / "b"), "--allow-dirty", "--steps", "3", "--warmup", "1",
            "--save-steps", "3", "--players", "3", "--refs", "2", "--cap", "16", "--dim", "8",
            "--hidden", "16"]

    def run(name, *extra):
        out = tmp_path / name
        assert train([*base, "--runs", str(out), "--name", name, *extra]) == 0
        (r,) = out.glob("*")
        return torch.load(r / "step3.pth", weights_only=False)["state_dict"]

    a = run("plain")
    b = run("empty", "--more-moves", str(tmp_path / "m0"), "--host-moves")
    assert all(torch.equal(a[k], b[k]) for k in a)
    c = run("more", "--more-moves", str(tmp_path / "m"), "--host-moves")
    assert not all(torch.equal(a[k], c[k]) for k in a)


def _ext_dir(base, d, counts, seed=11, source="aicup-test"):
    """A fake ``test-extract`` dir: ``counts[j]`` games for added identity j, read with
    ``base``'s reader."""
    mb = json.loads((base / "meta.json").read_text(encoding="utf-8"))
    d.mkdir()
    group = np.repeat(np.arange(len(counts)), counts)
    n = len(group)
    rng = np.random.default_rng(seed)
    np.save(d / "moves.npy", (rng.normal(size=(n * 12, FEAT)) + 5).astype(np.float16))
    np.save(d / "ply.npy", np.tile(np.arange(12) * 2, n).astype(np.int16))
    np.save(d / "offsets.npy", np.arange(0, n * 12 + 1, 12).astype(np.int64))
    np.save(d / "avg.npy", rng.normal(size=(n, 4 * WIDTH)).astype(np.float32))
    np.save(d / "group.npy", group)
    meta = {"source": source, "players": len(counts), "val": 0, "games": n,
            "reader": mb["reader"], "state": {}}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def test_test_extract_numbers_candidates_pool_by_pool(tmp_path, monkeypatch):
    """Candidates numbered pool by pool in sorted id order, games in game id order; the
    dir passes --ext-moves' check (source aicup-test) and a wrong source is refused."""
    import aicup_go.player.kg_head as kg

    monkeypatch.setenv("PYTHONHASHSEED", "0")
    rows = {"pub.csv": [("g3", "pub_p_2", "(;SZ[19];B[aa])", "B"), ("g1", "pub_p_1", "(;SZ[19];B[bb])", "B"),
                        ("g2", "pub_p_1", "(;SZ[19];B[cc])", "B")],
            "priv.csv": [("h1", "priv_p_1", "(;SZ[19];B[dd])", "B")]}
    for name, rs in rows.items():
        with open(tmp_path / name, "w", encoding="utf-8") as fh:
            fh.write("game_id,player_id,sgf_content,color\n")
            fh.writelines(",".join(r) + "\n" for r in rs)
    seen = []

    def fake(jobs, maxply, processes):
        seen.extend(jobs)
        n = len(jobs)
        return ([np.full((2, FEAT), i, np.float16) for i in range(n)],
                [np.arange(2, dtype=np.int16) for _ in range(n)], np.full(n, 2, np.int64),
                np.zeros((n, 4 * WIDTH)), {"maxply": maxply, "seconds": 0.0})

    monkeypatch.setattr(kg, "_read_jobs", fake)
    out = tmp_path / "ext"
    assert kg.test_extract(["--candidates", f"{tmp_path / 'pub.csv'},{tmp_path / 'priv.csv'}",
                            "--out", str(out), "--allow-dirty"]) == 0
    assert [s for s, _ in seen] == ["(;SZ[19];B[bb])", "(;SZ[19];B[cc])", "(;SZ[19];B[aa])",
                                    "(;SZ[19];B[dd])"]
    assert list(np.load(out / "group.npy")) == [0, 0, 1, 2]
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["source"] == "aicup-test" and meta["players"] == 3
    assert [p["candidates"] for p in meta["pools"]] == [2, 1]
    _train_moves_dir(tmp_path / "b")
    _ext_dir(tmp_path / "b", tmp_path / "t", [3, 3], source="aicup-test")
    m = Moves(tmp_path / "b", torch.device("cpu"), 16, ext=tmp_path / "t")
    assert m.meta["ext"]["players"] == 2
    _ext_dir(tmp_path / "b", tmp_path / "x", [3], source="other")
    with pytest.raises(SystemExit):
        Moves(tmp_path / "b", torch.device("cpu"), 16, ext=tmp_path / "x")


def test_test_extract_questions_groups_each_question(tmp_path, monkeypatch):
    """--questions reads the official question files, every question a group of its games in the
    order given (sgf_1, sgf_2, ...), pool by pool in sorted question id order; source
    aicup-test-questions, which --ext-moves refuses."""
    import aicup_go.player.kg_head as kg

    monkeypatch.setenv("PYTHONHASHSEED", "0")
    head = ["question_id", "num_games"] + [f"sgf_{i}" for i in range(1, 4)] + [f"color_{i}" for i in range(1, 4)]
    rows = {"pub.csv": [["pub2_q_0002", "1", "(;B[aa])", "", "", "W", "", ""],
                        ["pub2_q_0001", "3", "(;B[ba])", "(;B[bb])", "(;B[bc])", "B", "W", "B"]],
            "priv.csv": [["priv2_q_0001", "2", "(;B[ca])", "(;B[cb])", "", "W", "B", ""]]}
    for name, rs in rows.items():
        with open(tmp_path / name, "w", encoding="utf-8") as fh:
            fh.write(",".join(head) + "\n")
            fh.writelines(",".join(r) + "\n" for r in rs)
    seen = []

    def fake(jobs, maxply, processes):
        seen.extend(jobs)
        n = len(jobs)
        return ([np.full((2, FEAT), i, np.float16) for i in range(n)],
                [np.arange(2, dtype=np.int16) for _ in range(n)], np.full(n, 2, np.int64),
                np.zeros((n, 4 * WIDTH)), {"maxply": maxply, "seconds": 0.0})

    monkeypatch.setattr(kg, "_read_jobs", fake)
    out = tmp_path / "q"
    assert kg.test_extract(["--questions", f"{tmp_path / 'pub.csv'},{tmp_path / 'priv.csv'}",
                            "--out", str(out), "--allow-dirty"]) == 0
    assert seen == [("(;B[ba])", "B"), ("(;B[bb])", "W"), ("(;B[bc])", "B"), ("(;B[aa])", "W"),
                    ("(;B[ca])", "W"), ("(;B[cb])", "B")]
    assert list(np.load(out / "group.npy")) == [0, 0, 0, 1, 2, 2]
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["source"] == "aicup-test-questions" and meta["players"] == 3
    assert [p["candidates"] for p in meta["pools"]] == [2, 1] and [p["games"] for p in meta["pools"]] == [4, 2]
    with pytest.raises(SystemExit):  # one of the two
        kg.test_extract(["--out", str(tmp_path / "none"), "--allow-dirty"])
    _train_moves_dir(tmp_path / "b")
    _ext_dir(tmp_path / "b", tmp_path / "x", [3], source="aicup-test-questions")
    with pytest.raises(SystemExit):
        Moves(tmp_path / "b", torch.device("cpu"), 16, ext=tmp_path / "x")


def test_moves_with_external_players_lists_and_stats(tmp_path):
    """The external players come after the validation player, all training; their games
    stay out of the stats; with a more dir as well, the more games keep their places."""
    _train_moves_dir(tmp_path / "b")
    plain = Moves(tmp_path / "b", torch.device("cpu"), 16)
    _ext_dir(tmp_path / "b", tmp_path / "e", [9, 7])
    m = Moves(tmp_path / "b", torch.device("cpu"), 16, ext=tmp_path / "e")
    assert m.train == [0, 1, 2, 3, 5, 6] and m.val == [4]
    assert [len(g) for g in m.games] == [8, 8, 8, 8, 8, 9, 7]
    assert list(m.games[5]) == list(range(40, 49)) and list(m.games[6]) == list(range(49, 56))
    assert torch.equal(m.x[:len(plain.x)], plain.x)
    assert torch.equal(m.x[len(plain.x):].float(),
                       torch.from_numpy(np.load(tmp_path / "e" / "moves.npy")).float())
    assert all(torch.equal(u, v) for u, v in zip(m.stats(), plain.stats()))
    _more_dir(tmp_path / "b", tmp_path / "m", [3, 0, 2, 5])
    pm = Moves(tmp_path / "b", torch.device("cpu"), 16, more=tmp_path / "m")
    both = Moves(tmp_path / "b", torch.device("cpu"), 16, more=tmp_path / "m", ext=tmp_path / "e")
    assert [list(g) for g in both.games[:5]] == [list(g) for g in pm.games]
    assert [len(g) for g in both.games[5:]] == [9, 7] and both.games[5][0] == 50
    assert all(torch.equal(u, v) for u, v in zip(both.stats(), pm.stats()))
    _ext_dir(tmp_path / "b", tmp_path / "bad", [9, 7], source="other")
    with pytest.raises(SystemExit):
        Moves(tmp_path / "b", torch.device("cpu"), 16, ext=tmp_path / "bad")


def test_train_with_external_players(tmp_path, monkeypatch):
    """--ext-moves trains (another head than the plain one); an empty-handed run is the
    plain head bit for bit."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    _train_moves_dir(tmp_path / "b")
    _ext_dir(tmp_path / "b", tmp_path / "e", [8, 8, 8])
    base = ["--moves", str(tmp_path / "b"), "--allow-dirty", "--steps", "3", "--warmup", "1",
            "--save-steps", "3", "--players", "3", "--refs", "2", "--cap", "16", "--dim", "8",
            "--hidden", "16", "--host-moves"]

    def run(name, *extra):
        out = tmp_path / name
        assert train([*base, "--runs", str(out), "--name", name, *extra]) == 0
        (r,) = out.glob("*")
        return torch.load(r / "step3.pth", weights_only=False)

    a, a2 = run("plain"), run("plain2")
    assert all(torch.equal(a["state_dict"][k], a2["state_dict"][k]) for k in a["state_dict"])
    e = run("ext", "--ext-moves", str(tmp_path / "e"))
    assert not all(torch.equal(a["state_dict"][k], e["state_dict"][k]) for k in a["state_dict"])
    assert e["moves_meta"]["ext"]["players"] == 3
    assert torch.equal(a["state_dict"]["mu"], e["state_dict"]["mu"])


def test_shuffle_owners_keeps_counts_within_strata():
    """The shuffle control: the same games, dealt out again within each stratum; every owner keeps
    how many games of each stratum it had; the same seed deals the same way."""
    from aicup_go.player.kg_head import shuffle_owners

    games = [np.arange(0, 6), np.arange(6, 10), np.arange(10, 18)]
    st = np.array([0, 1] * 9)
    a = shuffle_owners(games, st, 5)
    assert [len(g) for g in a] == [6, 4, 8]
    assert sorted(np.concatenate(a).tolist()) == list(range(18))
    for g0, g1 in zip(games, a):
        assert sorted(st[g0].tolist()) == sorted(st[g1].tolist())
    assert all(np.array_equal(u, v) for u, v in zip(a, shuffle_owners(games, st, 5)))
    assert not all(np.array_equal(u, v) for u, v in zip(a, games))
    with pytest.raises(ValueError):
        shuffle_owners(games, st[:5], 5)


def test_moves_ext_shuffle_within_pool_and_colour(tmp_path):
    """The shuffle control: --ext-shuffle deals the external players' games out again within pool
    and colour (ply parity), counts kept; the competition players and the stats are untouched."""
    _train_moves_dir(tmp_path / "b")
    _ext_dir(tmp_path / "b", tmp_path / "e", [6, 6, 6, 6])
    e = tmp_path / "e"
    ply = np.load(e / "ply.npy")
    for g in (1, 3, 7, 13, 20):  # a few white games
        ply[g * 12:(g + 1) * 12] += 1
    np.save(e / "ply.npy", ply)
    meta = json.loads((e / "meta.json").read_text(encoding="utf-8"))
    meta["pools"] = [{"candidates": 2}, {"candidates": 2}]
    (e / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    plain = Moves(tmp_path / "b", torch.device("cpu"), 16, ext=e)
    m = Moves(tmp_path / "b", torch.device("cpu"), 16, seed=3, ext=e, ext_shuffle=True)
    n0 = 5
    assert [list(g) for g in m.games[:n0]] == [list(g) for g in plain.games[:n0]]
    assert m.meta["ext"]["shuffle"] == "pool,colour"
    first = m.ply[torch.from_numpy(m.off[:-1])].numpy() % 2

    def strata(gs):
        return [sorted(first[g].tolist()) for g in gs]

    assert strata(m.games[n0:]) == strata(plain.games[n0:])
    pool = [set(np.concatenate(plain.games[n0 + 2 * k:n0 + 2 * k + 2]).tolist()) for k in (0, 1)]
    for k in (0, 1):
        assert set(np.concatenate(m.games[n0 + 2 * k:n0 + 2 * k + 2]).tolist()) == pool[k]
    assert [list(g) for g in m.games[n0:]] != [list(g) for g in plain.games[n0:]]
    assert all(torch.equal(u, v) for u, v in zip(m.stats(), plain.stats()))
    with pytest.raises(SystemExit):
        Moves(tmp_path / "b", torch.device("cpu"), 16, ext_shuffle=True)


def test_train_with_ext_shuffle(tmp_path, monkeypatch):
    """The shuffle control: --ext-shuffle trains another head than --ext-moves alone and repeats
    bit for bit."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    _train_moves_dir(tmp_path / "b")
    _ext_dir(tmp_path / "b", tmp_path / "e", [8, 8, 8])
    base = ["--moves", str(tmp_path / "b"), "--allow-dirty", "--steps", "3", "--warmup", "1",
            "--save-steps", "3", "--players", "3", "--refs", "2", "--cap", "16", "--dim", "8",
            "--hidden", "16", "--host-moves", "--ext-moves", str(tmp_path / "e")]

    def run(name, *extra):
        out = tmp_path / name
        assert train([*base, "--runs", str(out), "--name", name, *extra]) == 0
        (r,) = out.glob("*")
        return torch.load(r / "step3.pth", weights_only=False)

    e, s, s2 = run("ext"), run("shuf", "--ext-shuffle"), run("shuf2", "--ext-shuffle")
    assert all(torch.equal(s["state_dict"][k], s2["state_dict"][k]) for k in s["state_dict"])
    assert not all(torch.equal(e["state_dict"][k], s["state_dict"][k]) for k in e["state_dict"])
    assert s["moves_meta"]["ext"]["shuffle"] == "pool,colour"


def test_train_stop_at_keeps_the_full_runs_checkpoints(tmp_path, monkeypatch):
    """--stop-at N ends the run after step N; the checkpoints up to N are the full run's
    bit for bit (the schedule is still that of --steps)."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    _train_moves_dir(tmp_path / "b")
    base = ["--moves", str(tmp_path / "b"), "--allow-dirty", "--steps", "5", "--warmup", "1",
            "--save-steps", "2,5", "--players", "3", "--refs", "2", "--cap", "16", "--dim", "8",
            "--hidden", "16"]

    def run(name, *extra):
        out = tmp_path / name
        assert train([*base, "--runs", str(out), "--name", name, *extra]) == 0
        (r,) = out.glob("*")
        return r

    full, short = run("full"), run("short", "--stop-at", "2")
    a, b = (torch.load(r / "step2.pth", weights_only=False)["state_dict"] for r in (full, short))
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not (short / "step5.pth").exists()
    with pytest.raises(SystemExit):
        run("bad", "--stop-at", "6")


def _pooled_ext(base, d, counts, pools):
    _ext_dir(base, d, counts)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    meta["pools"] = [{"candidates": n} for n in pools]
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def test_moves_ext_pool_and_holdout(tmp_path):
    """--ext-pool keeps one pool's identities (in order, after the validation player);
    --ext-holdout drops each kept identity's game at that place."""
    _train_moves_dir(tmp_path / "b")
    _pooled_ext(tmp_path / "b", tmp_path / "e", [10, 10, 10, 10, 10], [2, 3])
    plain = Moves(tmp_path / "b", torch.device("cpu"), 16, ext=tmp_path / "e")
    m = Moves(tmp_path / "b", torch.device("cpu"), 16, ext=tmp_path / "e", ext_pool=1,
              ext_holdout=3)
    n0 = 5
    assert m.train == [0, 1, 2, 3, 5, 6, 7] and len(m.games) == n0 + 3
    for j, g in enumerate(m.games[n0:]):
        full = plain.games[n0 + 2 + j]
        assert list(g) == [x for i, x in enumerate(full) if i != 3]
    assert m.meta["ext"]["pool"] == 1 and m.meta["ext"]["holdout"] == 3
    assert all(torch.equal(u, v) for u, v in zip(m.stats(), plain.stats()))
    for bad in ({"ext_pool": 2}, {"ext_holdout": 10}):
        with pytest.raises(SystemExit):
            Moves(tmp_path / "b", torch.device("cpu"), 16, ext=tmp_path / "e", **bad)
    with pytest.raises(SystemExit):
        Moves(tmp_path / "b", torch.device("cpu"), 16, ext_pool=0)


def test_batch_short_identity_keeps_queries_apart():
    """An identity with fewer games than refs + QUERY: its query games are QUERY distinct
    games none of which is among its references (repeated to fill the slots); a full player's
    draw is the plain one."""
    from aicup_go.player.kg_head import QUERY

    m = Moves.__new__(Moves)
    m.games = [np.arange(0, 20), np.arange(20, 29)]
    per = 10 + QUERY
    out = m.batch([1, 0], per, np.random.default_rng(4)).reshape(2, per)
    refs, q = out[0, :10], out[0, 10:]
    assert len(set(q.tolist())) == QUERY and not set(q.tolist()) & set(refs.tolist())
    assert set(refs.tolist()) | set(q.tolist()) == set(range(20, 29))
    rng = np.random.default_rng(4)
    rng.permutation(m.games[1])
    assert list(out[1]) == list(rng.choice(m.games[0], per, replace=False))


def test_train_short_pooled_heldout_identities(tmp_path, monkeypatch):
    """--ext-pool --ext-holdout --ext-short trains on 9-game identities and repeats bit for
    bit; without --ext-short the short identities are refused."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    _train_moves_dir(tmp_path / "b")
    _pooled_ext(tmp_path / "b", tmp_path / "e", [7, 7, 7, 7], [2, 2])
    base = ["--moves", str(tmp_path / "b"), "--allow-dirty", "--steps", "3", "--warmup", "1",
            "--save-steps", "3", "--players", "3", "--refs", "2", "--cap", "16", "--dim", "8",
            "--hidden", "16", "--host-moves", "--ext-moves", str(tmp_path / "e"),
            "--ext-pool", "0", "--ext-holdout", "1"]

    def run(name, *extra):
        out = tmp_path / name
        assert train([*base, "--runs", str(out), "--name", name, *extra]) == 0
        (r,) = out.glob("*")
        return torch.load(r / "step3.pth", weights_only=False)

    a, b = run("s", "--ext-short"), run("s2", "--ext-short")
    assert all(torch.equal(a["state_dict"][k], b["state_dict"][k]) for k in a["state_dict"])
    assert a["moves_meta"]["ext"]["players kept"] == 2
    with pytest.raises(SystemExit):
        run("no")
    # --ge2e-game-out trains another head, again bit for bit
    c, d = (run(n, "--ext-short", "--ge2e-game-out") for n in ("g", "g2"))
    assert all(torch.equal(c["state_dict"][k], d["state_dict"][k]) for k in c["state_dict"])
    assert not all(torch.equal(a["state_dict"][k], c["state_dict"][k]) for k in a["state_dict"])
    # --ext-frac draws a share of each step from the 2 kept identities
    f, f2 = (run(n, "--ext-short", "--ge2e-game-out", "--ext-frac", "0.5") for n in ("f", "f2"))
    assert all(torch.equal(f["state_dict"][k], f2["state_dict"][k]) for k in f["state_dict"])
    assert not all(torch.equal(c["state_dict"][k], f["state_dict"][k]) for k in c["state_dict"])
    for bad in ("0.9", "1.0", "-0.5"):  # 3 of 3 from 2 identities; all; negative
        with pytest.raises(SystemExit):
            run("x" + bad.replace(".", "").replace("-", "m"), "--ext-short", "--ext-frac", bad)


def test_ext_share_draw_counts():
    """n_ext external identities and the rest own players, none twice."""
    from aicup_go.player.kg_head import ext_share_draw

    rng = np.random.default_rng(0)
    ext, own = list(range(100, 160)), list(range(100))
    for _ in range(20):
        got = ext_share_draw(rng, ext, own, 16, 64)
        assert len(got) == 64 and len(set(got)) == 64
        assert sum(p >= 100 for p in got) == 16


def test_train_with_mixup_loo(tmp_path, monkeypatch):
    """--mixup-loo trains another head than plain --mixup (same seed), repeats bit for bit,
    and needs --mixup."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    _train_moves_dir(tmp_path / "b")
    base = ["--moves", str(tmp_path / "b"), "--allow-dirty", "--steps", "3", "--warmup", "1",
            "--save-steps", "3", "--players", "3", "--refs", "2", "--cap", "16", "--dim", "8",
            "--hidden", "16", "--host-moves", "--mixup", "0.4"]

    def run(name, *extra):
        out = tmp_path / name
        assert train([*base, "--runs", str(out), "--name", name, *extra]) == 0
        (r,) = out.glob("*")
        return torch.load(r / "step3.pth", weights_only=False)

    plain, loo, loo2 = run("plain"), run("loo", "--mixup-loo"), run("loo2", "--mixup-loo")
    assert all(torch.equal(loo["state_dict"][k], loo2["state_dict"][k]) for k in loo["state_dict"])
    assert not all(torch.equal(plain["state_dict"][k], loo["state_dict"][k])
                   for k in plain["state_dict"])
    assert plain["config"] == loo["config"]
    with pytest.raises(SystemExit):
        train([*base[:-2], "--runs", str(tmp_path / "x"), "--mixup-loo"])
