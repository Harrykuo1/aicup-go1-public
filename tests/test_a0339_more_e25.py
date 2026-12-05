"""多練的 e25 型頭（analysis/A0339_more_e25.py）：頭清單的核對（8 個名字與它們的 run；``--any-heads`` 照名字結尾認池）、
真題矩陣的格式（只算自己那池）與逐位比。"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("a0339", ROOT / "analysis" / "A0339_more_e25.py")
a0339 = importlib.util.module_from_spec(spec)
sys.modules["a0339"] = a0339
spec.loader.exec_module(a0339)

from aicup_go.player.kg_lr import job_key
from aicup_go.submit.formats import (
    CandidateGame,
    Question,
    read_questions,
    write_candidates,
    write_questions,
)

TAGS = (("pub", "public"), ("priv", "private"))


def mats(seed: int, n: int = 7) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(n, n)) for _ in range(2)]


def fake_scores(n: int = 40, seed: int = 0, same_half: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for f in a0339.FOLDS:
        out[f] = {}
        for x in a0339.arms_needed():
            s = rng.random(n)
            out[f][x] = {"score": s, "rank": rng.integers(1, 9, n), "top1": rng.integers(0, n, n)}
        if same_half:
            out[f][a0339.u_arm(0.5)] = out[f][a0339.u_arm(0.0)]
    return out


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_new_heads(d: Path, meta: dict, n: int, skip: str | None = None, bad_sha: str | None = None) -> None:
    d.mkdir(parents=True, exist_ok=True)
    sums = []
    for p in a0339.POOLS:
        for r in a0339.NEW:
            for f in a0339.FOLDS:
                name = a0339.new_name(r, p, f)
                if name == skip:
                    continue
                key = f"{p}_k1{f}"
                info = {"C": 10.0, "sha256": "x" * 64,
                        "checkpoint": f"runs/20261123-0100_player_{name}-move-M_A-s{a0339.SEEDS[r]}/step10000.pth"}
                arr = {key: np.random.default_rng(len(sums)).normal(size=(n, n)).astype(np.float32),
                       f"hash_{key}": meta[f"hash_{key}"], f"cands_{p}": meta[f"cands_{p}"],
                       "info": np.array(json.dumps(info))}
                path = d / f"{name}.npz"
                np.savez(path, **arr)
                h = a0339.sha256(path)
                sums.append(f"{'0' * 64 if name == bad_sha else h}  {path.name}\n")
    (d / "SHA256SUMS").write_text("".join(sums), encoding="utf-8")


def fake_meta(n: int = 6) -> dict:
    meta = {}
    for p in a0339.POOLS:
        meta[f"cands_{p}"] = np.array([f"{p}_p_v2-{i:03d}" for i in range(n)])
        for f in a0339.FOLDS:
            meta[f"hash_{p}_k1{f}"] = np.array(f"h-{p}-{f}")
    return meta


def heads_file(path: Path, ckdir: Path, drop: str | None = None, rename: tuple[str, str] | None = None) -> dict:
    lines, shas = ["# test"], {}
    for r in a0339.NEW:
        for tag in a0339.POOLS.values():
            for f in a0339.FOLDS:
                n = f"e85{r}{tag}{f}"
                ck = ckdir / f"20261123-0100_player_e85-{r}-{tag}{f}-move-M_A-s{a0339.SEEDS[r]}" / "step10000.pth"
                ck.parent.mkdir(parents=True, exist_ok=True)
                ck.write_bytes(n.encode())
                shas[n] = sha_bytes(n.encode())
                if n == drop:
                    continue
                lines.append(f"{rename[1] if rename and n == rename[0] else n}={ck}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return shas


def test_heads_list_needs_the_eight_names_and_their_runs(tmp_path):
    heads_file(tmp_path / "ok.txt", tmp_path / "ck")
    hs = a0339.heads_list(tmp_path / "ok.txt")
    assert len(hs) == 8 and {h["pool"] for h in hs if "p0" in h["name"]} == {"pub"}
    heads_file(tmp_path / "miss.txt", tmp_path / "ck", drop="e85t75p1f5")
    with pytest.raises(SystemExit):
        a0339.heads_list(tmp_path / "miss.txt")
    heads_file(tmp_path / "swap.txt", tmp_path / "ck", rename=("e85k72p0f0", "e85k72p0f5"))
    with pytest.raises(SystemExit):  # 名字和 checkpoint 的臂對不上 → 停
        a0339.heads_list(tmp_path / "swap.txt")


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def tiny_run(d: Path, shas: dict, n: int = 12, nq: int = 8, dim: int = 16, seed: int = 0) -> Path:
    """上傳 run 形狀的小考卷（canon/player：每池 n 位候選各 10 盤、nq 題）＋假的 kg_head cache（8 個新頭＋哨兵 head）。"""
    rng = np.random.default_rng(seed)
    canon = d / "canon/player"
    canon.mkdir(parents=True)
    names = sorted(shas)
    keys, rows = [], []
    for p, tag in TAGS:
        centre = unit(rng.normal(size=(n, dim)))
        games, qs = [], []
        for c in range(n):
            for g in range(10):
                sgf, colour = f"(;SZ[19]C[{p}-{c}-{g}])", "BW"[(c + g) % 2]
                games.append(CandidateGame(f"{p}_g_v2-{c:03d}{g}", f"{p}_p_v2-{c:03d}", sgf, colour))
                keys.append(job_key(sgf, colour))
                rows.append([unit(centre[c] + 0.3 * rng.normal(size=dim)) for _ in names])
        rng.shuffle(games)
        for qn in range(nq):
            owner, k = int(rng.integers(n)), (1, 2, 3, 5)[qn % 4]
            sgfs = tuple(f"(;SZ[19]C[{p}-q{qn}-{j}])" for j in range(k))
            cols = tuple("BW"[j % 2] for j in range(k))
            for s, c in zip(sgfs, cols):
                keys.append(job_key(s, c))
                rows.append([unit(centre[owner] + 0.3 * rng.normal(size=dim)) for _ in names])
            qs.append(Question(f"{p}_q_v2-{nq - qn:04d}", sgfs, cols))
        write_candidates(canon / f"player_identification_candidates_{tag}.csv", games)
        write_questions(canon / f"player_identification_test_{tag}.csv", qs)
    cache = d / "kg" / "features.npz"
    cache.parent.mkdir()
    np.savez(cache, keys=np.array(keys), head_names=np.array(names), head_sha256=np.array([shas[x] for x in names]),
             **{f"head_{h}": np.stack([r[h] for r in rows]) for h in range(len(names))})
    return cache


def test_test_matrix_format_own_pool_and_compare(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    shas = heads_file(tmp_path / "heads.txt", tmp_path / "ck")
    cache = tiny_run(tmp_path / "run", shas)
    base = ["test-matrix", "--cache", str(cache), "--run", str(tmp_path / "run"), "--heads", str(tmp_path / "heads.txt"),
            "--workers", "2"]
    assert a0339.main([*base, "--out", str(tmp_path / "o1")]) == 0
    for h in a0339.heads_list(tmp_path / "heads.txt"):
        z = np.load(tmp_path / "o1" / f"{h['name']}.npz")
        p = h["pool"]
        assert sorted(z.files) == sorted([f"{p}__scores", f"{p}__cands", f"{p}__qids"])  # 只有自己那池
        tag = dict(TAGS)[p]
        qs = read_questions(tmp_path / "run/canon/player" / f"player_identification_test_{tag}.csv")
        assert list(z[f"{p}__qids"]) == [q.question_id for q in qs]
        assert list(z[f"{p}__cands"]) == [f"{p}_p_v2-{c:03d}" for c in range(12)]
        assert z[f"{p}__scores"].shape == (8, 12) and z[f"{p}__scores"].dtype == np.float64
    assert a0339.main([*base, "--compare", str(tmp_path / "o1"), "--out", str(tmp_path / "o2")]) == 0
    with np.load(cache) as c:  # 改一點點向量 → 逐位比不同 → 回 4
        arr = {k: c[k] for k in c.files}
    arr["head_0"] = arr["head_0"] + 1e-6
    np.savez(cache, **arr)
    assert a0339.main([*base, "--compare", str(tmp_path / "o1"), "--out", str(tmp_path / "o3")]) == 4
    arr["head_sha256"] = np.array(["0" * 64] * len(arr["head_names"]))
    np.savez(cache, **arr)
    with pytest.raises(SystemExit):  # 快取的頭不是清單上的 checkpoint 讀的 → 停
        a0339.main([*base, "--out", str(tmp_path / "o4")])


# --any-heads 用的頭清單：qpl 兩頭＋上傳版 k71 兩頭換名；名字不是 e85、run 名也不是 e85 的
E94 = ("e94qplp0f0", "e94qplp0f5", "e25k71mp0f0", "e25k71mp0f5")


def any_heads_file(path: Path, ckdir: Path, names: tuple[str, ...]) -> dict:
    lines, shas = ["# any-heads test"], {}
    for n in names:
        ck = ckdir / f"20261123-0800_player_some-run-{n}" / "step10000.pth"
        ck.parent.mkdir(parents=True, exist_ok=True)
        ck.write_bytes(n.encode())
        shas[n] = sha_bytes(n.encode())
        lines.append(f"{n}={ck}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return shas


def test_heads_list_any_heads_reads_the_pool_off_the_name(tmp_path):
    any_heads_file(tmp_path / "e94.txt", tmp_path / "ck", (*E94, "x7p1f5"))
    hs = a0339.heads_list(tmp_path / "e94.txt", any_heads=True)
    assert [h["name"] for h in hs] == [*E94, "x7p1f5"]
    assert {h["name"]: h["pool"] for h in hs} == {**{n: "pub" for n in E94}, "x7p1f5": "priv"}
    with pytest.raises(SystemExit):  # 不給 --any-heads：只收 e85 的 8 個頭
        a0339.heads_list(tmp_path / "e94.txt")
    for bad in (("e94qplp2f0",), ("e94qplp0f3",), ("e94-qpl-p0f0",), ("p0f0",), ("e94qplp0f0", "e94qplp0f0")):
        any_heads_file(tmp_path / "bad.txt", tmp_path / "ck", bad)
        with pytest.raises(SystemExit):  # 結尾不是池＋折、名字有「-」、前面沒有字、重複 → 停
            a0339.heads_list(tmp_path / "bad.txt", any_heads=True)
    (tmp_path / "empty.txt").write_text("# nothing\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        a0339.heads_list(tmp_path / "empty.txt", any_heads=True)


def test_heads_list_any_heads_leaves_the_e85_list_alone(tmp_path):
    """--any-heads 也收 e85 的 8 個頭，認的池相同；和不給時的結果逐項相同。"""
    heads_file(tmp_path / "ok.txt", tmp_path / "ck")
    assert a0339.heads_list(tmp_path / "ok.txt", any_heads=True) == a0339.heads_list(tmp_path / "ok.txt")


def test_test_matrix_any_heads_own_pool_and_compare(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    shas = any_heads_file(tmp_path / "heads.txt", tmp_path / "ck", E94)
    cache = tiny_run(tmp_path / "run", shas)
    base = ["test-matrix", "--cache", str(cache), "--run", str(tmp_path / "run"), "--heads", str(tmp_path / "heads.txt"),
            "--workers", "2"]
    with pytest.raises(SystemExit):  # 不給 --any-heads：e94 的名字不收
        a0339.main([*base, "--out", str(tmp_path / "o0")])
    assert a0339.main([*base, "--any-heads", "--out", str(tmp_path / "o1")]) == 0
    info = json.loads((tmp_path / "o1" / "a0339_test.json").read_text(encoding="utf-8"))
    assert sorted(info["files"]) == sorted(f"{n}.npz" for n in E94) and "any heads" in info
    for n in E94:
        z = np.load(tmp_path / "o1" / f"{n}.npz")
        assert sorted(z.files) == ["pub__cands", "pub__qids", "pub__scores"]  # 都是 p0：只有 public
        assert z["pub__scores"].shape == (8, 12) and z["pub__scores"].dtype == np.float64
    assert a0339.main([*base, "--any-heads", "--compare", str(tmp_path / "o1"), "--out", str(tmp_path / "o2")]) == 0
    assert (tmp_path / "o1" / "SHA256SUMS").read_text() == (tmp_path / "o2" / "SHA256SUMS").read_text()
    with np.load(cache) as c:  # 改一點點向量 → 逐位比不同 → 回 4
        arr = {k: c[k] for k in c.files}
    arr["head_0"] = arr["head_0"] + 1e-6
    np.savez(cache, **arr)
    assert a0339.main([*base, "--any-heads", "--compare", str(tmp_path / "o1"), "--out", str(tmp_path / "o3")]) == 4
