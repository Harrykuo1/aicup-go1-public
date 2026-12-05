"""sur 版比對頭：每手份量 w＝max(0.05, 1 − π)，越可預測的手份量越輕（不重練，只改 17 個比對頭的池化）。

π＝Human SL（rank_1k）給實下點的機率，和逐手特徵出自同一次前向（``kg_head.MoveReader(pi=True)``）；注意力的 logit 加
log w、平均池化用 w 加權（``MoveHead(weight=…)``）。組版時 17 個比對頭成員的份量乘 (1 − α)，另加 17 個 sur 版矩陣成員，
份量＝α × 原份量。子指令：``test-matrix``（``kg_head cache --sur all`` 的快取 → 每個 sur 頭在正式題的矩陣，``matrices``
格式；``--compare`` 和前一次逐位比）。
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
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

POOLS = ("pub", "priv")
RUN = "runs/20261119-162637_player-v2"  # 上傳 run
MEMBER = re.compile(r"_player_(g48t?-[a-z0-9]+)-final")


def say(*x) -> None:
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def remapped(path: str, rules: list[str]) -> str:
    """``OLD=NEW``：路徑不存在、以 OLD 開頭、換成 NEW 之後存在 → 換（同 ``official_check`` 的 --remap）。"""
    for old, new in (r.split("=", 1) for r in rules):
        if not resolve(path).exists() and path.startswith(old) and resolve(new + path[len(old):]).exists():
            return new + path[len(old):]
    return path


def khead_list(run: Path, rules: list[str] | None = None) -> list[dict]:
    """上傳 run 的 start.txt 的 khead（`scripts/run_player_v2.sh` 的順序）→ 快取裡的頭名（head、head2…）、pkg13 的成員名、存檔。"""
    from A0259_official_check import start_args

    out = []
    for i, it in enumerate(start_args(run)["khead"].split(",")):
        if re.search(r":C[0-9]", it):
            it = it[:it.rindex(":C")]
        path = remapped(it.rsplit(":", 1)[0], rules or [])
        m = MEMBER.search(path)
        if not m:
            raise SystemExit(f"khead {path}: not a g48/g48t head")
        out.append({"name": "head" if i == 0 else f"head{i + 1}", "member": f"{m.group(1)}-lr", "path": path})
    if len(out) != 17:
        raise SystemExit(f"{run}/start.txt: {len(out)} K-heads (17 expected)")
    return out


def canon_files(run: Path) -> tuple[dict, dict]:
    from aicup_go.bench.layout import candidates_file, player_test_file
    from aicup_go.submit.formats import read_candidates, read_questions

    canon = run / "canon/player"
    return ({p: read_questions(canon / player_test_file(p)) for p in POOLS},
            {p: read_candidates(canon / candidates_file(p)) for p in POOLS})


# ----- test-matrix ------------------------------------------------------------------------------------------------

G: dict = {}  # fork 出去的工作程序讀：題目、候選


def _matrix(job):
    from aicup_go.bench.evaluate import EpisodeInput
    from aicup_go.player.kg_head import KHeadCached

    cache, head, ckpt, p = job
    t = time.time()
    m = KHeadCached(features=cache, head=head, checkpoint=ckpt, C=10.0, threads=1)  # 上傳成員的類別與設定
    cands, qids, s = m.predict(EpisodeInput({p: G["qs"][p]}, {p: G["cs"][p]}))[p]
    if list(cands) != sorted({g.player_id for g in G["cs"][p]}) or list(qids) != [q.question_id for q in G["qs"][p]]:
        raise SystemExit(f"{head} {p}: candidates or questions out of order")
    s = np.asarray(s, dtype=np.float64)
    if s.shape != (len(qids), len(cands)) or not np.isfinite(s).all():
        raise SystemExit(f"{head} {p}: matrix shape or values")
    return head, p, s, round(time.time() - t, 1)


def compare_caches(new: Path, old: Path, names: list[str]) -> dict:
    """只報告：新快取（重讀）的原本的頭、kg-lr 特徵和上傳批次的快取比（鍵對齊）。"""
    with np.load(new, allow_pickle=False) as a, np.load(old, allow_pickle=False) as b:
        ka, kb = [str(k) for k in a["keys"]], [str(k) for k in b["keys"]]
        if set(ka) != set(kb):
            return {"same keys": False}
        pos = {k: i for i, k in enumerate(kb)}
        idx = np.array([pos[k] for k in ka])
        ha, hb = [str(h) for h in a["head_names"]], [str(h) for h in b["head_names"]]
        res = {"same keys": True, "same key order": ka == kb}
        x, y = np.asarray(a["x"]), np.asarray(b["x"])[idx]
        res["x (kg-lr features)"] = {"identical": bool(np.array_equal(x, y)), "max abs diff": float(np.abs(x - y).max())}
        for n in names:
            u, v = np.asarray(a[f"head_{ha.index(n)}"]), np.asarray(b[f"head_{hb.index(n)}"])[idx]
            cos = (u * v).sum(1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-12)
            res[n] = {"identical": bool(np.array_equal(u, v)), "max abs diff": float(np.abs(u - v).max()),
                      "min cos": float(cos.min())}
        res["all identical"] = bool(res["x (kg-lr features)"]["identical"]
                                    and all(res[n]["identical"] for n in names))
    return res


def cmd_test_matrix(a) -> int:
    from aicup_go.common.repro import env_snapshot, git_state, require_hash_seed

    require_hash_seed()
    t0 = time.time()
    run, cache = resolve(a.run), resolve(a.cache)
    heads = khead_list(run, a.remap)
    with np.load(cache, allow_pickle=False) as z:
        names = [str(h) for h in z["head_names"]]
        shas = dict(zip(names, (str(s) for s in z["head_sha256"])))
    sx = a.suffix  # "-sur"；"" 只給自我測試：原本的頭（上傳快取上應等於 recheck 存的 17 個成員矩陣）
    for h in heads:
        h["sha256"] = sha256(resolve(h["path"]))
        for n in (h["name"], h["name"] + sx):
            if n not in names:
                raise SystemExit(f"{cache}: no head {n} (kg_head cache --sur all?)")
            if shas[n] != h["sha256"]:
                raise SystemExit(f"{cache}: head {n} was read with another checkpoint than {h['path']}")
    G["qs"], G["cs"] = canon_files(run)
    out = resolve(a.out)
    out.mkdir(parents=True, exist_ok=False)
    todo = [h["name"] + sx for h in heads] + ([h["name"] for h in heads] if a.recheck and sx else [])
    path_of = {h["name"] + s: str(resolve(h["path"])) for h in heads for s in ("", sx)}
    jobs = [(str(cache), n, path_of[n], p) for n in todo for p in POOLS]
    res = {}
    with get_context("fork").Pool(a.workers) as mp:
        for head, p, s, sec in mp.imap_unordered(_matrix, jobs):
            res[(head, p)] = s
            say(f"{head} {p}: {sec} 秒（累計 {time.time() - t0:.0f}）")
    info = {"a0340": "test-matrix", "suffix": sx, "cache": a.cache, "cache digest": read_digest(cache), "run": a.run,
            "heads": heads, "files": {}, "state": git_state(), "env": env_snapshot()}
    sums = {}
    for h in heads:
        arrays = {}
        for p in POOLS:
            arrays[f"{p}__scores"] = res[(h["name"] + sx, p)]
            arrays[f"{p}__cands"] = np.asarray(sorted({g.player_id for g in G["cs"][p]}))
            arrays[f"{p}__qids"] = np.asarray([q.question_id for q in G["qs"][p]])
        f = out / f"{h['member']}.npz"
        np.savez(f, **arrays)
        sums[f.name] = sha256(f)
        info["files"][f.name] = {"head": h["name"] + sx, "sha256": sums[f.name],
                                 "shape": list(arrays["pub__scores"].shape)}
    (out / "SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k, v in sums.items()), encoding="utf-8")
    # 只報告：sur 版和原本的頭差多少（第 1 名相同的比例）
    if a.recheck:
        rz = np.load(resolve(a.recheck), allow_pickle=False)
        chk = {}
        for h in heads:
            for p in POOLS:
                s0, ss = res[(h["name"], p)], res[(h["name"] + sx, p)]
                r = np.asarray(rz[f"{p}__{h['member']}"], dtype=np.float64)
                chk[f"{p} {h['member']}"] = {
                    "re-read head vs recheck: max abs diff": float(np.abs(s0 - r).max()),
                    "identical": bool(np.array_equal(s0, r)),
                    "sur top-1 = head top-1": float((ss.argmax(1) == s0.argmax(1)).mean())}
        info["re-read heads vs recheck (report only)"] = chk
        info["re-read heads all identical to recheck"] = all(v["identical"] for v in chk.values())
    if a.upload_cache and resolve(a.upload_cache).exists():
        info["re-read vs upload cache (report only)"] = compare_caches(cache, resolve(a.upload_cache),
                                                                       [h["name"] for h in heads])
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
        say(f"和 {a.compare} 比：{'17 個矩陣檔陣列逐位相同' if ok else f'不同 {bad}'}")
    info["seconds"] = round(time.time() - t0)
    write_json(out / "a0340_test.json", info)
    say(f"寫好 {out}（{len(sums)} 個矩陣檔，{info['seconds']} 秒）")
    return 0 if ok else 4


def read_digest(cache: Path) -> str | None:
    d = cache.with_name(cache.name + ".digest")
    return d.read_text(encoding="ascii").strip() if d.exists() else None


# ----- main -------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("test-matrix")
    t.add_argument("--cache", required=True, help="kg_head cache --sur all 的檔")
    t.add_argument("--run", default=RUN, help="上傳 run（start.txt 的 khead、canon/player）")
    t.add_argument("--out", required=True)
    t.add_argument("--compare", default="", help="前一次的輸出資料夾：陣列要逐位相同")
    t.add_argument("--upload-cache", default="", help="上傳批次的快取（只報告：重讀的原本的頭比對）")
    t.add_argument("--recheck", default="", help="official_check recheck 的 recheck_scores.npz（只報告）")
    t.add_argument("--remap", action="append", default=[], help="OLD=NEW（存檔不在原路徑時換前綴）")
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--suffix", default="-sur", help="\"\"＝原本的頭（自我測試：上傳快取上要等於 recheck 的成員矩陣）")
    a = ap.parse_args(argv)
    return {"test-matrix": cmd_test_matrix}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
