"""對手下法相似度成員：比較題目盤與候選參考棋中「對手那一方」的下法向量。

每盤對手那一方的手餵給 6 個 g48 比對頭（``rank_new_members.KHeads``），每盤每頭一個單位向量（每池每一方存快取）。
計分（每池各自）：題目盤和參考盤的對手向量餘弦，每頭每列 z 分數、6 頭平均再 z → s；候選分數＝他參考盤上的 max s（``max``）
或 τ·log mean exp(s/τ)、τ＝1（``lse``），多盤題各盤相加。子指令：``official``（官方候選留一盤 → ``opp_max.npz``、
``opp_lse.npz``）、``test``（正式題 → ``opp_max_test.npz``、``opp_lse_test.npz``，組合用的成員）；兩者的 ``--merge``
把各池分開算的輸出合成一份。

只用官方檔案裡的棋譜比較下法；不推測任何人的真實身分，也不用外部資料。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

# 讀棋的 worker（forkserver）會把本檔當 __mp_main__ 再匯入一次，它們只跑 `kg_lr.own_positions`：不載 torch、
# rank_new_members 這些重模組（它被匯入時自己的 __name__ 不是 __mp_main__，擋不住，所以在這裡擋）。
if __name__ != "__mp_main__":
    import A0282_rank_new_members as nm  # KHeads、HEADS、KHEAD_DIR、side_label、save_npz…
    import torch

FOLDS, KS, NSPLITS = list(range(10)), [1, 2, 3, 5], 3  # 同 style_tilt_official
POOLS = ("pub", "priv")
VARIANTS = {"max": None, "lse": 1.0}  # 變體 → 溫度 τ（max 沒有溫度）
STEM = {"max": "opp_max", "lse": "opp_lse"}
BUF = 64  # 攢幾盤一起過 K-head
GAMES = 10  # 每位候選的盤數


def say(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def resolve(p: str | Path) -> Path:
    q = Path(p)
    return q if q.is_absolute() else ROOT / q


def hd_of(sgf: str) -> int:
    from aicup_go.player.hd_member import hd_of as _hd

    return int(_hd(sgf))


def numerics() -> None:
    """同 tilt 成員的設定（確定性核心＋TF32），要在任何 CUDA 動作之前呼叫。"""
    nm.numerics()


# ---- 讀棋：一方的 K-head 指紋 -------------------------------------------------------------------------

def rows_digest(rows: list[tuple[str, str, int]], side: str) -> str:
    """讀哪些盤、讀哪一色（快取的身分證）。"""
    h = hashlib.sha256()
    for sgf, color, hd in rows:
        h.update(hashlib.blake2b(sgf.encode(), digest_size=16).digest())
        h.update(nm.side_label(color, hd, side).encode())
    return h.hexdigest()


def read_fp(rows: list[tuple[str, str, int]], side: str, kh, processes: int) -> tuple[np.ndarray, np.ndarray, float]:
    """rows：(sgf, 候選執色, HD)，照順序讀 ``side``（own／opp）那一方的手 → 每盤 (頭數, 維度) 指紋 float32、
    讀到的手數（0＝那一方沒有手，指紋＝空盤的輸出，同 `KHeadMember._empty`）、秒數。"""
    from aicup_go.player.kg_head import MoveReader

    t0 = time.time()
    reader = MoveReader(processes=processes)
    jobs = [(sgf, nm.side_label(color, hd, side)) for sgf, color, hd in rows]
    empty = kh.embed([(np.zeros((0, 2 * nm.WIDTH), np.float32), np.zeros(0, np.int64))])[0]
    fp = np.repeat(empty[None], len(rows), axis=0)
    moves = np.zeros(len(rows), np.int32)
    buf: list[tuple[int, np.ndarray, np.ndarray]] = []

    def flush() -> None:
        if buf:
            emb = kh.embed([(x, ply) for _, x, ply in buf])
            for j, (gi, _x, ply) in enumerate(buf):
                fp[gi] = emb[j]
                moves[gi] = len(ply)
            buf.clear()

    for done, (gi, x, ply) in enumerate(reader.iter_games(jobs), start=1):
        buf.append((gi, x, np.asarray(ply)))
        if len(buf) >= BUF:
            flush()
        if done % 1000 == 0:
            say(f"  讀了 {done}／{len(rows)} 盤（{done / max(time.time() - t0, 1e-9):.2f} 盤／秒）")
    flush()
    if not np.isfinite(fp).all():
        raise SystemExit("指紋有非有限值")
    return fp, moves, time.time() - t0


def cache_meta(kind: str, source: str, pool: str, sub: int, side: str, rows, kh, reader_params: dict) -> dict:
    return {"script": "A0292", "kind": kind, "source": source, "pool": pool, "sub": sub, "side": side,
            "games": len(rows), "rows sha256": rows_digest(rows, side), "khead": kh.describe_short(),
            "reader": reader_params, "buf": BUF}


def get_fp(path: Path | None, meta: dict, rows, side: str, kh, processes: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """有快取（設定完全相同）就讀，沒有就讀棋再存。回傳 (指紋, 手數, 說明)。"""
    if path is not None and path.exists():
        got = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if got != json.loads(json.dumps(meta, ensure_ascii=False)):
            diff = sorted(k for k in set(got) | set(meta) if got.get(k) != meta.get(k))
            raise SystemExit(f"快取 {path} 的設定不同（{diff}）；換一個 --cache-dir")
        z = np.load(path)
        fp, moves = z["fp"], z["moves"]
        return fp, moves, {"cache": str(path), "cache sha256": nm.sha256_file(path), "read seconds": 0.0}
    fp, moves, sec = read_fp(rows, side, kh, processes)
    info = {"cache": None, "read seconds": round(sec, 1), "games per second": round(len(rows) / max(sec, 1e-9), 2)}
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        nm.save_npz(path, {"fp": fp, "moves": moves})
        nm.json_dump(path.with_suffix(".json"), meta)
        info.update({"cache": str(path), "cache sha256": nm.sha256_file(path)})
    return fp, moves, info


class Heads:
    """``rank_new_members.KHeads`` 加一個不含檔案路徑的說明（存檔換了位置，快取設定也能比對）。"""

    def __init__(self, role: str, names: list[str], khead_dir: str, device) -> None:
        self.kh = nm.KHeads(role, names, khead_dir, device)

    def embed(self, items):
        return self.kh.embed(items)

    def describe(self) -> dict:
        return self.kh.describe()

    def describe_short(self) -> dict:
        d = self.kh.describe()
        return {"role": d["role"], "heads": d["heads"], "sha256": d["sha256"], "dim": d["dim"]}


def make_heads(a, device) -> Heads:
    return Heads(a.khead_role, [h for h in a.heads.split(",") if h], a.khead_dir, device)


# ---- 計分 ---------------------------------------------------------------------------------------------

def zrows(x: np.ndarray) -> np.ndarray:
    m = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True)
    return (x - m) / np.where(sd > 0, sd, 1.0)


def unit(fp: np.ndarray) -> np.ndarray:
    v = np.asarray(fp, np.float64)
    n = np.linalg.norm(v, axis=2, keepdims=True)
    return v / np.where(n > 0, n, 1.0)


def sim(Q: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Q (題目盤, 頭, 維)、R (參考盤, 頭, 維) → (題目盤, 參考盤)：每頭餘弦、每列在全部參考盤上 z、頭平均、再 z。"""
    Qn, Rn = unit(Q), unit(R)
    acc = np.zeros((len(Qn), len(Rn)))
    for h in range(Qn.shape[1]):
        acc += zrows(Qn[:, h] @ Rn[:, h].T)
    return zrows(acc / Qn.shape[1])


def cand_scores(s: np.ndarray, n: int, m: int, tau: float | None) -> np.ndarray:
    """s 的欄照候選排（每人連續 m 盤參考）→ (題目盤, 候選)：max 或 τ·log mean exp(s/τ)。"""
    v = s.reshape(len(s), n, m)
    if tau is None:
        return v.max(axis=2)
    top = v.max(axis=2, keepdims=True)
    return tau * (np.log(np.exp((v - top) / tau).sum(axis=2)) + top[..., 0] / tau - np.log(m))


def split_matrices(fp: np.ndarray, n: int, q: np.ndarray) -> dict[str, np.ndarray]:
    """一組題（``official_check`` 的切法 q：每位候選題目那幾盤的位置）→ 每個變體一個 (n, n)：列＝候選 i 的題目、欄＝候選 j。"""
    k = q.shape[1]
    gidx = np.arange(n * GAMES).reshape(n, GAMES)
    qmask = np.zeros((n, GAMES), bool)
    qmask[np.arange(n)[:, None], q] = True
    if (qmask.sum(axis=1) != k).any():
        raise SystemExit("切法裡同一位候選的題目盤重複")
    refs = np.concatenate([gidx[c][~qmask[c]] for c in range(n)])  # 候選順序，每人 10 − k 盤
    qg = gidx[qmask].reshape(n, k)  # 每列：候選 i 的題目各盤（位置順序；相加與順序無關）
    s = sim(fp[qg.reshape(-1)], fp[refs])
    return {v: cand_scores(s, n, GAMES - k, tau).reshape(n, k, n).sum(axis=1) for v, tau in VARIANTS.items()}


def question_matrices(qfp: np.ndarray, qof: np.ndarray, nq: int, cfp: np.ndarray, n: int) -> dict[str, np.ndarray]:
    """正式題：題目各盤 × 全部候選盤（候選順序，每人 10 盤）→ 每個變體一個 (題數, 候選數)。"""
    s = sim(qfp, cfp)
    out = {}
    for v, tau in VARIANTS.items():
        c = cand_scores(s, n, GAMES, tau)
        m = np.zeros((nq, n))
        np.add.at(m, qof, c)
        out[v] = m
    return out


# ---- official -----------------------------------------------------------------------------------------

def official_setup(test_dir: str, sub: int):
    """同 ``style_tilt_official``：候選檔（``candidates2``）、``official_check`` 的切法（--sub 只留每池前 N 位）。"""
    from A0259_official_check import read_test_games, setup_pools, split_names

    full = read_test_games(resolve(test_dir))
    splits = split_names(FOLDS, KS, NSPLITS)
    if sub:
        keep = {p: set(sorted({g.player_id for g in full[p]})[:sub]) for p in POOLS}
        full = {p: [g for g in full[p] if g.player_id in keep[p]] for p in POOLS}
    return setup_pools({p: full[p] for p in POOLS}, splits), splits


def pool_rows(st: dict, p: str) -> tuple[list[str], list[tuple[str, str, int]]]:
    cands, by = st["order"][p]
    rows = [(g.sgf, g.color, hd_of(g.sgf)) for c in cands for g in by[c]]
    return cands, rows


def pool_of(key: str) -> str | None:
    for p in POOLS:
        if re.search(rf"(^|_){p}(_|$)", key):
            return p
    return None


def merge(dirs: list[str], out_dir: str, test: bool) -> int:
    """各池分開算的輸出合成一份（每個變體一個檔；池不能重複、鍵與內容原樣）。"""
    out = resolve(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    suffix = "_test" if test else ""
    src: dict = {}
    names = []
    for v in VARIANTS:
        arrays: dict = {}
        for d in dirs:
            f = resolve(d) / f"{STEM[v]}{suffix}.npz"
            z = np.load(f)
            for k in z.files:
                p = k.split("__")[0] if test else pool_of(k)
                if k in arrays or p not in POOLS:
                    raise SystemExit(f"{f}：{k} 重複或認不出是哪一池")
                arrays[k] = z[k]
            src[str(f)] = nm.sha256_file(f)
        pools = sorted({k.split("__")[0] if test else pool_of(k) for k in arrays})
        if pools != sorted(POOLS):
            raise SystemExit(f"合併後的池不對：{pools}")
        name = f"{STEM[v]}{suffix}.npz"
        nm.save_npz(out / name, dict(sorted(arrays.items())))
        names.append(name)
    nm.write_sums(out, names)
    runs = {}  # 各池那次的 a0292.json（讀棋設定、診斷「再戰會不會跨到題目」）原樣帶過來
    for d in dirs:
        f = resolve(d) / "a0292.json"
        runs[str(resolve(d))] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    nm.json_dump(out / "a0292.json", {"merged from": src, "runs": runs,
                                      "files": dict(zip(names, (nm.sha256_file(out / x) for x in names)))})
    say(f"合併好 {out}：" + "、".join(names))
    return 0


def self_excluded_sim(F: np.ndarray, chunk: int = 1000) -> np.ndarray:
    """每盤對「其他全部盤」的相似度（成員的算法：每頭每列 z、頭平均、再 z；自己那格不算進平均與標準差），
    (n, n) float32，對角線填 −inf。分塊算，省記憶體。"""
    Fn = unit(F)
    n = len(Fn)
    out = np.empty((n, n), np.float32)

    def zr(x, rows):
        x[np.arange(len(rows)), rows] = np.nan
        return (x - np.nanmean(x, axis=1, keepdims=True)) / np.nanstd(x, axis=1, keepdims=True)

    for lo in range(0, n, chunk):
        rows = np.arange(lo, min(n, lo + chunk))
        acc = sum(zr(Fn[rows, h] @ Fn[:, h].T, rows) for h in range(Fn.shape[1]))
        z = zr(acc / Fn.shape[1], rows)
        z[np.arange(len(rows)), rows] = -np.inf
        out[rows] = z
    return out


def transfer_diag(cfp: np.ndarray, qfp: np.ndarray, n_cand: int) -> dict:
    """題目盤的對手在候選參考棋裡找到「像同一人」的比例，和參考棋彼此之間一樣多嗎？
    - 參考盤 g：對其他全部參考盤的最大相似度（含同一位候選的其他 9 盤）；對照＝只對其他候選的盤（沒有再戰的可能）。
    - 題目盤：對全部參考盤的最大相似度（主人的 10 盤在裡面，但不知道是誰）。
    門檻取對照的 95%、99%、99.9% 分位；「多出來的比例」＝超過門檻的比例 − 對照的比例。"""
    owner = np.repeat(np.arange(n_cand), GAMES)
    S = self_excluded_sim(cfp)
    same = owner[:, None] == owner[None, :]
    ref_all = S.max(axis=1)
    ref_null = np.where(same, -np.inf, S).max(axis=1)
    ref_own = np.where(same, S, -np.inf).max(axis=1)
    del S
    q_all = sim(qfp, cfp).max(axis=1) if len(qfp) else np.zeros(0)
    res: dict = {"reference games": len(cfp), "question games": len(qfp), "thresholds": {}}
    for qq in (0.95, 0.99, 0.999):
        t = float(np.quantile(ref_null, qq))
        pr, pn, pq = float(np.mean(ref_all > t)), float(np.mean(ref_null > t)), float(np.mean(q_all > t)) if len(q_all) else None
        res["thresholds"][f"null {qq}"] = {
            "t": t, "reference games above (all others)": pr, "reference games above (other candidates only = null)": pn,
            "reference games whose own candidate's other 9 games are above": float(np.mean(ref_own > t)),
            "question games above (all references)": pq,
            "excess, reference games": pr - pn, "excess, question games": None if pq is None else pq - pn,
            "question excess / reference excess": None if pq is None or pr <= pn else (pq - pn) / (pr - pn)}
    res["quantiles"] = {name: {str(x): float(np.quantile(v, x)) for x in (0.5, 0.9, 0.99)}
                        for name, v in (("reference, all others", ref_all), ("reference, null", ref_null),
                                        ("question, all references", q_all)) if len(v)}
    return res


def cmd_official(a) -> int:
    from A0259_official_check import official_id

    from aicup_go.submit.formats import read_questions
    from aicup_go.submit.v2 import set_files

    if a.merge:
        return merge(a.merge, a.out, test=False)
    pools = tuple(x for x in POOLS if x in a.pools.split(","))
    if not pools or set(a.pools.split(",")) - set(POOLS):
        raise SystemExit(f"--pools {a.pools}")
    numerics()
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = resolve(a.out)
    out.mkdir(parents=True, exist_ok=False)
    st, splits = official_setup(a.test_dir, a.sub)
    kh = make_heads(a, device)
    from aicup_go.player.kg_head import MoveReader

    rp = MoveReader(processes=a.processes).params()
    info: dict = {"script": "A0292_player_opp_identity.py official", "git": nm.git_commit(), "test dir": a.test_dir, "sub": a.sub,
                  "side": "opp", "variants": {v: {"tau": t} for v, t in VARIANTS.items()}, "khead": kh.describe(),
                  "reader": rp, "splits": splits, "pools computed": list(pools), "pools": {}}
    arrays: dict = {v: {} for v in VARIANTS}
    for p in pools:
        cands, rows = pool_rows(st, p)
        hd = np.array([r[2] for r in rows])
        meta = cache_meta("candidates", a.test_dir, p, a.sub, "opp", rows, kh, rp)
        cpath = resolve(a.cache_dir) / f"{p}-opp.npz" if a.cache_dir else None
        fp, moves, ci = get_fp(cpath, meta, rows, "opp", kh, a.processes)
        info["pools"][p] = {"candidates": len(cands), "games": len(rows), "games without opponent move": int((moves == 0).sum()),
                            "HD >= 2 (side swapped)": int((hd >= 2).sum()), "opponent moves (median)": float(np.median(moves)),
                            **ci}
        say(f"{p}：{len(rows)} 盤對手那方的指紋（{ci['read seconds']:.0f} 秒；快取 {ci['cache']}）")
        if a.questions:  # 診斷：題目盤的對手（題目檔 test2；不進矩陣）
            qs = read_questions(set_files(resolve(a.test_dir), p + "2")[0])
            if a.sub:
                qs = qs[:a.sub]
            qrow = [(sg, col, hd_of(sg)) for q in qs for sg, col in zip(q.sgfs, q.colors, strict=True)]
            qmeta = cache_meta("questions", a.test_dir, p, a.sub, "opp", qrow, kh, rp)
            qfp, _, qi = get_fp(resolve(a.cache_dir) / f"{p}-q-opp.npz" if a.cache_dir else None, qmeta, qrow, "opp",
                                kh, a.processes)
            t1 = time.time()
            info["pools"][p]["transfer check (data only, no answers)"] = {**transfer_diag(fp, qfp, len(cands)),
                                                                         "questions read": qi,
                                                                         "seconds": round(time.time() - t1, 1)}
            d = info["pools"][p]["transfer check (data only, no answers)"]["thresholds"]["null 0.99"]
            say(f"{p}：題目盤 {len(qrow)} 盤；對照 99% 門檻上多出來的比例：參考盤 {d['excess, reference games']:+.4f}、"
                f"題目盤 {d['excess, question games']:+.4f}")
        t0 = time.time()
        for s in splits:
            m = split_matrices(fp, len(cands), np.asarray(st["q"][(p, s)]))
            for v in VARIANTS:
                if not np.isfinite(m[v]).all():
                    raise SystemExit(f"{p} {s} {v}：非有限值")
                arrays[v][f"{p}_{s}"] = m[v].astype(np.float32)
                arrays[v][f"hash_{p}_{s}"] = np.asarray(st["hash"][(p, s)])
        for v in VARIANTS:  # 候選用官方編號存（同 style_tilt_official）
            arrays[v][f"cands_{p}"] = np.asarray([official_id(c) for c in cands])
            arrays[v][f"pool_hash_{p}"] = np.asarray(st["pool hash"][p])
        info["pools"][p]["matrix seconds"] = round(time.time() - t0, 1)
        say(f"{p}：{len(splits)} 組題的矩陣 {time.time() - t0:.0f} 秒")
    names = []
    for v in VARIANTS:
        name = f"{STEM[v]}.npz"
        nm.save_npz(out / name, arrays[v])
        names.append(name)
    nm.write_sums(out, names)
    info["files"] = {x: nm.sha256_file(out / x) for x in names}
    nm.json_dump(out / "a0292.json", info)
    say(f"寫好 {out}：" + "、".join(f"{x}（{info['files'][x][:12]}…）" for x in names))
    return 0


# ---- test（正式題） ------------------------------------------------------------------------------------

def cmd_test(a) -> int:
    from aicup_go.bench.layout import candidates_file, player_test_file
    from aicup_go.submit.formats import read_candidates, read_questions

    if a.merge:
        return merge(a.merge, a.out, test=True)
    pools = tuple(x for x in POOLS if x in a.pools.split(","))
    if not pools or set(a.pools.split(",")) - set(POOLS):
        raise SystemExit(f"--pools {a.pools}")
    numerics()
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = resolve(a.out)
    out.mkdir(parents=True, exist_ok=False)
    canon = resolve(a.run) / "canon/player"
    kh = make_heads(a, device)
    from aicup_go.player.kg_head import MoveReader

    rp = MoveReader(processes=a.processes).params()
    info: dict = {"script": "A0292_player_opp_identity.py test", "git": nm.git_commit(), "run": a.run, "sub": a.sub, "side": "opp",
                  "variants": {v: {"tau": t} for v, t in VARIANTS.items()}, "khead": kh.describe(), "reader": rp,
                  "pools computed": list(pools), "pools": {}}
    arrays: dict = {v: {} for v in VARIANTS}
    for p in pools:
        qs = read_questions(canon / player_test_file(p))
        cs = read_candidates(canon / candidates_file(p))
        cands = sorted({g.player_id for g in cs})
        if a.sub:
            qs, cands = qs[:a.sub], cands[:a.sub]
            cs = [g for g in cs if g.player_id in set(cands)]
        by = {c: sorted((g for g in cs if g.player_id == c), key=lambda g: g.game_id) for c in cands}
        if {len(v) for v in by.values()} != {GAMES}:
            raise SystemExit(f"{p}：有候選不是剛好 {GAMES} 盤")
        crow = [(g.sgf, g.color, hd_of(g.sgf)) for c in cands for g in by[c]]
        qrow = [(sg, col, hd_of(sg)) for q in qs for sg, col in zip(q.sgfs, q.colors, strict=True)]
        qof = np.repeat(np.arange(len(qs)), [len(q.sgfs) for q in qs])
        cdir = resolve(a.cache_dir) if a.cache_dir else None
        cfp, cmov, cinf = get_fp(cdir / f"{p}-test-cand-opp.npz" if cdir else None,
                                 cache_meta("test candidates", a.run, p, a.sub, "opp", crow, kh, rp), crow, "opp", kh,
                                 a.processes)
        qfp, qmov, qinf = get_fp(cdir / f"{p}-test-q-opp.npz" if cdir else None,
                                 cache_meta("test questions", a.run, p, a.sub, "opp", qrow, kh, rp), qrow, "opp", kh,
                                 a.processes)
        t0 = time.time()
        m = question_matrices(qfp, qof, len(qs), cfp, len(cands))
        for v in VARIANTS:
            if not np.isfinite(m[v]).all():
                raise SystemExit(f"{p} {v}：非有限值")
            arrays[v][f"{p}__scores"] = m[v]
            arrays[v][f"{p}__cands"] = np.asarray(cands)
            arrays[v][f"{p}__qids"] = np.asarray([q.question_id for q in qs])
        info["pools"][p] = {"questions": len(qs), "candidates": len(cands), "candidate games": len(crow),
                            "question games": len(qrow),
                            "games without opponent move": int((cmov == 0).sum() + (qmov == 0).sum()),
                            "HD >= 2 (side swapped)": int(sum(r[2] >= 2 for r in crow + qrow)),
                            "candidates read": cinf, "questions read": qinf, "matrix seconds": round(time.time() - t0, 1)}
        say(f"{p}：題目 {len(qs)}（{len(qrow)} 盤）、候選 {len(cands)}（{len(crow)} 盤）；讀 "
            f"{cinf['read seconds'] + qinf['read seconds']:.0f} 秒")
    names = []
    for v in VARIANTS:
        name = f"{STEM[v]}_test.npz"
        nm.save_npz(out / name, arrays[v])
        names.append(name)
    nm.write_sums(out, names)
    info["files"] = {x: nm.sha256_file(out / x) for x in names}
    nm.json_dump(out / "a0292.json", info)
    say(f"寫好 {out}：" + "、".join(names))
    return 0


# ---- main ----------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    from aicup_go.common.repro import require_hash_seed

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def heads(x) -> None:
        x.add_argument("--heads", default=",".join(nm.HEADS))
        x.add_argument("--khead-role", choices=("ma", "final", "clean"), default="final")
        x.add_argument("--khead-dir", default=nm.KHEAD_DIR)
        x.add_argument("--processes", type=int, default=8)

    o = sub.add_parser("official", help="官方候選留一盤的矩陣（style_tilt_official 的格式，每個變體一個檔）")
    o.add_argument("--test-dir", default="data/raw/test/20261108/player")
    o.add_argument("--out", required=True)
    o.add_argument("--cache-dir", default="", help="指紋快取的資料夾（有就讀、沒有就讀完存起來）")
    o.add_argument("--pools", default="pub,priv", help="只讀、只算某一池")
    o.add_argument("--merge", nargs="+", default=[], help="把各池分開算的輸出資料夾合成一份（不讀棋）")
    o.add_argument("--sub", type=int, default=0, help="煙霧測試：每池只用前 N 位候選（雜湊就和整包對不上）")
    o.add_argument("--no-questions", dest="questions", action="store_false",
                   help="不讀題目盤（預設會讀 11-08 題目檔的對手那方，只診斷題目盤的對手下法是否和候選參考棋的對手相似，不進矩陣）")
    heads(o)
    t = sub.add_parser("test", help="正式題的矩陣（style_tilt_test 的格式，每個變體一個檔）")
    t.add_argument("--run", default="runs/20261119-162637_player-v2")
    t.add_argument("--out", required=True)
    t.add_argument("--cache-dir", default="")
    t.add_argument("--pools", default="pub,priv")
    t.add_argument("--merge", nargs="+", default=[])
    t.add_argument("--sub", type=int, default=0, help="煙霧測試：每池只取前 N 題、前 N 位候選（不能拿去組版）")
    heads(t)
    a = ap.parse_args(argv)
    require_hash_seed()
    return {"official": cmd_official, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
