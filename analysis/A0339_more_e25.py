"""e25 型比對頭（在官方候選參考棋上訓練）的正式題矩陣。

``test-matrix``：一份 ``kg_head cache``（正式題）→ 每個頭在自己那池的矩陣（400 題 × 600 位；``KHeadCached``，C 10、一條
執行緒，和上傳的比對頭成員同一個類別與設定），``official_check variant`` 的 ``matrices`` 格式（``<pool>__scores``、
``__cands``、``__qids``）；``--any-heads`` 時頭名照結尾 ``<p0|p1><f0|f5>`` 認池；``--compare`` 和前一次逐位比。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "analysis")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

POOLS = {"pub": "p0", "priv": "p1"}
NEW = ("k72", "t75")    # 新練的頭
SEEDS = {"k72": 72, "t75": 75}
TAG = "e85"             # 頭名的開頭；真題的頭名 e85k72p0f0 …
FOLDS = ("f0", "f5")


def say(*x) -> None:
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(resolve(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jdump(obj, path: Path) -> None:
    def plain(o):
        if isinstance(o, dict):
            return {str(k): plain(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [plain(v) for v in o]
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plain(obj), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


# ---- test-matrix ---------------------------------------------------------------------------------------

G: dict = {}  # fork 出去的工作程序讀：題目、候選


def heads_list(path: str | Path, any_heads: bool = False) -> list[dict]:
    """``name=checkpoint`` 一行一個（# 註解）；名字 e85<k72|t75><p0|p1><f0|f5>，8 個都要有。

    ``any_heads``（``--any-heads``）：名字只要是英數字、以 <p0|p1><f0|f5> 結尾，就照結尾認池（p0＝public、
    p1＝private）；不核對 run 名、不核對個數（至少一個、名字不重複）。"""
    out = []
    for ln in resolve(path).read_text(encoding="utf-8").splitlines():
        if ln.strip() and not ln.lstrip().startswith("#"):
            n, c = (x.strip() for x in ln.split("=", 1))
            if any_heads:
                m = re.fullmatch(r"[A-Za-z0-9]+(p0|p1)(f0|f5)", n)
                if not m:
                    raise SystemExit(f"{path}: head name {n} (--any-heads: letters and digits ending in <p0|p1><f0|f5>)")
                out.append({"name": n, "pool": {v: k for k, v in POOLS.items()}[m.group(1)], "path": c})
                continue
            m = re.fullmatch(rf"{TAG}(k72|t75)(p0|p1)(f0|f5)", n)
            if not m:
                raise SystemExit(f"{path}: head name {n}")
            pool = {v: k for k, v in POOLS.items()}[m.group(2)]
            want = f"_player_{TAG}-{m.group(1)}-{m.group(2)}{m.group(3)}-move-M_A-s{SEEDS[m.group(1)]}/"
            if want not in c:
                raise SystemExit(f"{path}: {n}={c} is not an {want} run")
            out.append({"name": n, "pool": pool, "path": c})
    names = sorted(h["name"] for h in out)
    if any_heads:
        if not names or len(set(names)) != len(names):
            raise SystemExit(f"{path}: heads {names} (--any-heads: at least one, no name twice)")
        return out
    want = sorted(f"{TAG}{r}{t}{f}" for r in NEW for t in POOLS.values() for f in FOLDS)
    if names != want:
        raise SystemExit(f"{path}: heads {names}, want {want}")
    return out


def canon_files(run: Path) -> tuple[dict, dict]:
    from aicup_go.bench.layout import candidates_file, player_test_file
    from aicup_go.submit.formats import read_candidates, read_questions

    canon = run / "canon/player"
    return ({p: read_questions(canon / player_test_file(p)) for p in POOLS},
            {p: read_candidates(canon / candidates_file(p)) for p in POOLS})


def _matrix(job):
    from aicup_go.bench.evaluate import EpisodeInput
    from aicup_go.player.kg_head import KHeadCached

    cache, head, ckpt, p = job
    t = time.time()
    m = KHeadCached(features=cache, head=head, checkpoint=ckpt, C=10.0, threads=1)  # 上傳的比對頭成員的類別與設定
    cands, qids, s = m.predict(EpisodeInput({p: G["qs"][p]}, {p: G["cs"][p]}))[p]
    if list(cands) != sorted({g.player_id for g in G["cs"][p]}) or list(qids) != [q.question_id for q in G["qs"][p]]:
        raise SystemExit(f"{head} {p}: candidates or questions out of order")
    s = np.asarray(s, dtype=np.float64)
    if s.shape != (len(qids), len(cands)) or not np.isfinite(s).all():
        raise SystemExit(f"{head} {p}: matrix shape or values")
    return head, p, s, round(time.time() - t, 1)


def sentinel_check(new: Path, old: Path, name: str) -> dict:
    """只報告：同一個舊頭在新快取與 kgx-v1 的盤向量（鍵對齊）是否逐位相同。"""
    with np.load(new, allow_pickle=False) as a, np.load(old, allow_pickle=False) as b:
        ka, kb = [str(k) for k in a["keys"]], [str(k) for k in b["keys"]]
        ha, hb = [str(h) for h in a["head_names"]], [str(h) for h in b["head_names"]]
        if name not in ha or name not in hb:
            return {"head": name, "in both caches": False}
        if set(ka) != set(kb):
            return {"head": name, "same games": False}
        pos = {k: i for i, k in enumerate(kb)}
        idx = np.array([pos[k] for k in ka])
        u, v = np.asarray(a[f"head_{ha.index(name)}"]), np.asarray(b[f"head_{hb.index(name)}"])[idx]
        return {"head": name, "same games": True, "same checkpoint": str(a["head_sha256"][ha.index(name)])
                == str(b["head_sha256"][hb.index(name)]), "identical": bool(np.array_equal(u, v)),
                "max abs diff": float(np.abs(u - v).max())}


def cmd_test_matrix(a) -> int:
    from aicup_go.common.repro import env_snapshot, git_state, require_hash_seed

    require_hash_seed()
    t0 = time.time()
    run, cache = resolve(a.run), resolve(a.cache)
    heads = heads_list(a.heads, a.any_heads)
    with np.load(cache, allow_pickle=False) as z:
        names = [str(h) for h in z["head_names"]]
        shas = dict(zip(names, (str(s) for s in z["head_sha256"])))
    for h in heads:
        h["sha256"] = sha256(h["path"])
        if h["name"] not in names:
            raise SystemExit(f"{cache}: no head {h['name']}")
        if shas[h["name"]] != h["sha256"]:
            raise SystemExit(f"{cache}: head {h['name']} was read with another checkpoint than {h['path']}")
    G["qs"], G["cs"] = canon_files(run)
    out = resolve(a.out)
    out.mkdir(parents=True, exist_ok=False)
    jobs = [(str(cache), h["name"], str(resolve(h["path"])), h["pool"]) for h in heads]
    res = {}
    with get_context("fork").Pool(a.workers) as mp:
        for head, p, s, sec in mp.imap_unordered(_matrix, jobs):
            res[head] = (p, s)
            say(f"{head} {p}: {sec} 秒（累計 {time.time() - t0:.0f}）")
    info = {"a0339": "test-matrix", "cache": a.cache, "run": a.run, "heads list": a.heads, "heads": heads,
            "files": {}, "state": git_state(ROOT), "env": env_snapshot()}
    if a.any_heads:
        info["any heads"] = "the pool is read off each name's <p0|p1><f0|f5> ending; run names and count not checked"
    dig = cache.with_name(cache.name + ".digest")
    info["cache digest"] = dig.read_text(encoding="ascii").strip() if dig.exists() else None
    sums = {}
    for h in heads:
        p, s = res[h["name"]]
        arrays = {f"{p}__scores": s, f"{p}__cands": np.asarray(sorted({g.player_id for g in G["cs"][p]})),
                  f"{p}__qids": np.asarray([q.question_id for q in G["qs"][p]])}
        f = out / f"{h['name']}.npz"
        np.savez(f, **arrays)
        sums[f.name] = sha256(f)
        info["files"][f.name] = {"head": h["name"], "pool": p, "sha256": sums[f.name], "shape": list(s.shape)}
    (out / "SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k, v in sums.items()), encoding="utf-8")
    if a.sentinel and a.upload_cache and resolve(a.upload_cache).exists():
        info["sentinel re-read vs the extra heads' cache (report only)"] = sentinel_check(cache, resolve(a.upload_cache),
                                                                                          a.sentinel)
    ok = True
    if a.compare:  # 和前一次逐位比（陣列內容）
        bad = []
        for f in sums:
            with np.load(resolve(a.compare) / f) as x, np.load(out / f) as y:
                if sorted(x.files) != sorted(y.files) or not all(np.array_equal(x[k], y[k]) for k in x.files):
                    bad.append(f)
        ok = not bad
        first = (resolve(a.compare) / "SHA256SUMS").read_text(encoding="utf-8")
        info["compare"] = {"with": a.compare, "arrays equal": ok, "differ": bad,
                           "file SHA-256 equal": first == (out / "SHA256SUMS").read_text(encoding="utf-8")}
        say(f"和 {a.compare} 比：{f'{len(sums)} 個矩陣檔陣列逐位相同' if ok else f'不同 {bad}'}")
    info["seconds"] = round(time.time() - t0)
    jdump(info, out / "a0339_test.json")
    say(f"寫好 {out}（{len(sums)} 個矩陣檔，{info['seconds']} 秒）")
    return 0 if ok else 4


# ---- main ---------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("test-matrix")
    t.add_argument("--cache", required=True, help="kg_head cache of the official files with the 8 new heads")
    t.add_argument("--run", default="runs/20261119-162637_player-v2", help="the upload run (canon/player)")
    t.add_argument("--heads", required=True, help="name=checkpoint lines")
    t.add_argument("--any-heads", action="store_true",
                   help="any letters-and-digits names ending in <p0|p1><f0|f5> (pool from the ending), "
                        "run names and count not checked")
    t.add_argument("--out", required=True)
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--compare", help="an earlier test-matrix folder: arrays must be identical")
    t.add_argument("--sentinel", help="an old head read into the same cache (report only), e.g. e25k71p0f0")
    t.add_argument("--upload-cache", default="runs/20261120-093143_kgx-v1/features.npz",
                   help="the cache the upload's extra heads were read from (sentinel comparison)")
    a = ap.parse_args(argv)
    return {"test-matrix": cmd_test_matrix}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
