"""照題型校準的排除（組版最後一個打分步驟）：別題很可能屬於某位候選時，這題給他的分數打折，折扣依兩題的盤數而定。

最後分數 G＝B＋log g，log g_i(c)＝Σ_{j≠i} log(1 − (1 − ρ(k_i, k_j))·P_j(c))，P_j ∝ exp(z(F′)_j ÷ T)，T＝0.3，平均場
迭代 30 輪、阻尼 0.5；ρ 只看兩題的盤數 k：1+2、1+5 → 1（不排除），1+1 → 0.5，1+3 → 0.6，多盤配多盤 → 0.5。B＝底的
最後分數（``gated_combo`` 的拼列與 R7 之後，或只到 s-norm 的底）；F′＝融合＋修正包 A（s-norm 前，1～2 盤題含 maxsim）。
子指令 ``apply``：``readout_fix_a variant`` → 拼列與 R7 → 排除，寫上傳檔（設定為 null 的池不排除）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True  # import 其他分析程式時不留 __pycache__
ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "analysis")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

POOLS = ("pub", "priv")
KG = (1, 2, 3, 5)
T_DEC, ITERS, DAMP = 0.3, 30, 0.5
R11, R1M = 0.5, 1.0  # 1+1、1+2／1+5
RULE_R5_LO, RULE_R5_HI, RULE_R5_COLL = 0.5, 2.0, 0.8


def say(*x) -> None:
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(resolve(path), "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_array(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


# ---- 方法 ------------------------------------------------------------------------------------------------------

def zrows(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)


def rho_table(rmm: float, r13: float, r11: float = R11, r1m: float = R1M) -> dict:
    """(k_i, k_j) → ρ：1+1 r11；1+2、1+5 r1m；1+3 r13；多盤配多盤 rmm。"""
    tab = {}
    for a in KG:
        for b in KG:
            if a == 1 and b == 1:
                tab[(a, b)] = r11
            elif {a, b} in ({1, 2}, {1, 5}):
                tab[(a, b)] = r1m
            elif 1 in (a, b):
                tab[(a, b)] = r13
            else:
                tab[(a, b)] = rmm
    return tab


def table_of(setting: dict) -> dict:
    """設定檔的 ρ（rho_mm、rho_13、rho_11、rho_12_15）→ 表。"""
    return rho_table(float(setting["rho_mm"]), float(setting["rho_13"]), float(setting["rho_11"]),
                     float(setting["rho_12_15"]))


def typed_decode(Fp: np.ndarray, T: float, kind: np.ndarray, rho: dict, iters: int = ITERS,
                 damp: float = DAMP) -> np.ndarray:
    """log g_i(c)＝Σ_{j≠i} log(1 − (1 − ρ(k_i,k_j))·P_j(c))（平均場迭代）。ρ 全部相同時就是不分題型的排除。"""
    kind = np.asarray(kind)
    bad = sorted(set(kind.tolist()) - set(KG))
    if bad:
        raise SystemExit(f"每題的盤數只能是 {KG}（拿到 {bad}）")
    Fp = np.asarray(Fp, dtype=np.float64)
    if not np.isfinite(Fp).all() or (Fp.std(1) == 0).any():
        raise SystemExit("F′ 有非有限值或整列相同")
    L = zrows(Fp) / T
    L = L - L.max(1, keepdims=True)
    E = np.exp(L)
    P = E / E.sum(1, keepdims=True)
    logg = np.zeros_like(E)
    idx = {k: np.where(kind == k)[0] for k in KG}
    for _ in range(iters):
        new = np.zeros_like(E)
        for kj in KG:
            Pj = P[idx[kj]]
            for ki in KG:
                a = 1.0 - rho[(ki, kj)]
                if a == 0:
                    continue
                lt = np.log1p(-np.minimum(a * Pj, 0.999))
                tot = lt.sum(0, keepdims=True)
                if ki == kj:
                    new[idx[ki]] += tot - lt
                else:
                    new[idx[ki]] += tot
        logg = damp * logg + (1 - damp) * new
        Qm = E * np.exp(logg - logg.max(1, keepdims=True))
        P = Qm / Qm.sum(1, keepdims=True)
    return logg


def change_stats(B: np.ndarray, G: np.ndarray, kind: np.ndarray | None = None) -> dict:
    """改了第 1 名的題數、其中碰撞題（解碼前的第 1 名和別題相同）、第 1 名不重複比例。"""
    top1, new1 = B.argmax(1), G.argmax(1)
    cnt = np.bincount(top1, minlength=B.shape[1])
    ch = new1 != top1
    coll = cnt[top1] >= 2
    out = {"changed": int(ch.sum()), "changed collision": int((ch & coll).sum()),
           "collision share": round(float((ch & coll).sum() / ch.sum()), 4) if ch.any() else 0.0,
           "collision questions": int(coll.sum()),
           "distinct top-1 before": len(np.unique(top1)), "distinct top-1 after": len(np.unique(new1))}
    if kind is not None:
        out["changed by k"] = {str(k): int((ch & (np.asarray(kind) == k)).sum()) for k in KG}
    return out


def top5(M: np.ndarray) -> np.ndarray:
    """每列前 5 名（同分取編號小的）＝上傳的 `bench.run.to_predictions`。"""
    M = np.asarray(M, np.float64)
    return np.lexsort((np.broadcast_to(np.arange(M.shape[1]), M.shape), -M), axis=1)[:, :5]


def rule_r5(st: dict, sim_mean: float) -> dict:
    lo, hi = RULE_R5_LO * sim_mean, RULE_R5_HI * sim_mean
    share = st["changed collision"] / st["changed"] if st["changed"] else 0.0
    return {"改了第 1 名": st["changed"], "下限（0.5 × 模擬）": round(lo, 2), "上限（2 × 模擬）": round(hi, 2),
            "碰撞題比例": round(share, 4),
            "過": bool(lo <= st["changed"] <= hi and share >= RULE_R5_COLL)}


# ---- 設定檔 ----------------------------------------------------------------------------------------------------


def load_typed_config(path: Path) -> dict:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    d = cfg.get("a0346")
    if not isinstance(d, dict) or set(cfg) - {"label", "note", "a0346"}:
        raise SystemExit(f"{path}：不是 typed_exclusion 的設定（要有 label、a0346）")
    if d.get("base") not in ("v14-gate", "v13-sur"):
        raise SystemExit(f"{path}：base 要是 v14-gate 或 v13-sur")
    bc = resolve(d["base config"])
    if sha256(bc) != d["base config sha256"]:
        raise SystemExit(f"{bc} 的 SHA-256 和設定寫的不同")
    pools = {}
    for p in POOLS:
        v = d["pools"].get(p, "missing")
        if v == "missing":
            raise SystemExit(f"{path}：pools 少了 {p}（不做寫 null）")
        if v is not None and (float(v["T"]) <= 0 or int(v["iters"]) < 1 or not 0 <= float(v["damp"]) < 1
                              or any(not 0 <= float(v[k]) <= 1 for k in ("rho_mm", "rho_13", "rho_11", "rho_12_15"))
                              or float(v["rule R5 sim mean top-1 changes"]) < 0):
            raise SystemExit(f"{path} {p}：T > 0、iters >= 1、damp 在 [0, 1)、ρ 在 0～1、R5 的模擬平均 >= 0")
        pools[p] = v
    e86 = d.get("e86")
    if (d["base"] == "v14-gate") != isinstance(e86, dict):
        raise SystemExit(f"{path}：底 v14-gate 才要 e86 區塊")
    if isinstance(e86, dict):
        e25_members([], e86)  # drop prefix 的型別先核對（字串或字串的清單）
    return {"label": str(cfg["label"]), "base": d["base"], "base cfg": json.loads(bc.read_text(encoding="utf-8")),
            "base path": bc, "pools": pools, "e86": e86, "raw": d}


# ---- apply：包住 readout_fix_a variant，加上拼列、R7 與排除 ---------------------------------------------------

def e25_members(names: list[str], e86: dict) -> list[int]:
    """拼列與 R7 那一層的題目輪廓要拿掉的 e25 型成員（照融合的順序）：名字以 ``drop prefix`` 開頭。``drop prefix`` 是
    字串或字串的清單（例如 ``["kg-head:e25", "matrix:e94qpl"]``；任一個開頭符合就拿掉）。"""
    pre = e86["drop prefix"]
    if isinstance(pre, list) and pre and all(isinstance(x, str) and x for x in pre):
        pre = tuple(pre)
    elif not (isinstance(pre, str) and pre):
        raise SystemExit(f"e86 的 drop prefix 要是非空字串或非空字串的清單（拿到 {pre!r}）")
    return [i for i, n in enumerate(names) if n.startswith(pre)]


def e86_layer(self_, inp, p: str, cands, qids, fp, k: int, e86: dict, prof: dict, look, gq: dict, fix_rec: list) -> dict:
    """拼列＋R7（用 ``gated_combo``／``reciprocal_rerank`` 的函式）。回傳拼列與 R7 之後的最後分數與拼好的 F′。"""
    import A0259_official_check as A
    import A0262_readout_fix_a as R
    import A0336_reciprocal_rerank as r7
    import A0341_gated_combo as g

    import aicup_go.player.assign as amod
    from aicup_go.player.fusion import combine

    fus = self_.member.member
    S_B = None
    names = list(fus.names)
    mname = f"matrix:{e86['maxsim member']}"
    ms = [i for i, n in enumerate(names) if n == mname]
    e25 = e25_members(names, e86)
    if len(e25) != int(e86["expect dropped"]):
        raise SystemExit(f"{p}：E25 成員 {[names[i] for i in e25]}（應該 {e86['expect dropped']} 個 {e86['drop prefix']}…）")
    if len(ms) > 1:
        raise SystemExit(f"{p}：{mname} 出現 {len(ms)} 次")
    qid_ok, ng = gq[p]
    if list(qids) != qid_ok:
        raise SystemExit(f"{p}：題目順序不是 canon 檔的")
    outs = [fus.members[i].predict(inp)[p] for i in range(len(names))]
    for r in outs:
        if list(r[0]) != list(cands) or list(r[1]) != list(qids):
            raise SystemExit(f"{p}：成員的候選或題目順序不同")
    F_B = np.asarray(fp, np.float64)
    S_B = amod.snorm_scores(F_B, k)
    blk: dict = {"maxsim member": names[ms[0]] if ms else None, "maxsim weight": float(fus.weights[ms[0]]) if ms else 0.0}
    if ms:
        zrow = np.asarray(outs[ms[0]][2], np.float64)
        if (zrow[ng > g.MAXSIM_MAX_GAMES] != 0).any():
            raise SystemExit(f"{p}：maxsim 矩陣在 3 盤以上的列不是 0（要用 gate-matrix 的檔）")
        keepA = [i for i in range(len(names)) if i != ms[0]]
        F_A = combine([outs[i][2] for i in keepA], [fus.weights[i] for i in keepA])
        F_Bc = combine([r[2] for r in outs], fus.weights)
        off = ng > g.MAXSIM_MAX_GAMES
        if not np.array_equal(F_A[off], F_Bc[off]):
            raise SystemExit(f"{p}：3 盤以上的列加了 maxsim 之後融合分數變了")
        Fp_A = np.asarray(R.upload_pool_fix(p, cands, qids, F_A, inp, look, R.FIX["s_coef"], R.FIX["dm_coef"], fix_rec),
                          np.float64)
        S_A = amod.snorm_scores(Fp_A, k)
    else:
        Fp_A, S_A = F_B, S_B
    keepQ = [i for i in range(len(names)) if i not in ms and i not in e25]
    F_Q = combine([outs[i][2] for i in keepQ], [fus.weights[i] for i in keepQ])
    Qm = R.upload_pool_fix(p, cands, qids, F_Q, inp, look, R.FIX["s_coef"], R.FIX["dm_coef"], fix_rec)
    Pv = r7.profile_in_order(*prof[p], list(cands), A.official_id)
    w = float(e86["R7 weights"][p])
    S, G0, _ = g.splice_and_r7(S_A, S_B, np.asarray(Qm), Pv, ng, w)
    Fspl = F_B if Fp_A is F_B else np.where((ng <= g.MAXSIM_MAX_GAMES)[:, None], F_B, Fp_A)
    blk.update({"R7 weight": w, "S_A sha256": sha_array(S_A),
                "3+ game rows = the final without maxsim (bitwise)": bool(np.array_equal(S[ng > 2], S_A[ng > 2])),
                "1-game rows untouched by R7 (bitwise)": bool(np.array_equal(G0[ng < 2], S[ng < 2]))})
    return {"G0": G0, "Fspl": Fspl, "S_A": S_A, "S_B": S_B, "ng": ng, "blk": blk}


def run_apply(dcfg_path: Path, rest: list[str], suffix: str, expect_identical: bool, enforce_r5: bool = True) -> int:
    """``readout_fix_a variant``（＝``official_check variant``＋修正包 A）＋（拼列＋R7）＋照題型校準的排除。回傳 0＝成功。"""
    import A0259_official_check as A
    import A0262_readout_fix_a as R
    import A0336_reciprocal_rerank as r7
    import A0341_gated_combo as g

    import aicup_go.player.assign as amod
    from aicup_go.player.hd_member import canon_lookup

    dc = load_typed_config(dcfg_path)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--run", default=A.RUN)
    pre.add_argument("--out", required=True)
    pre.add_argument("--config", action="append")
    known, _ = pre.parse_known_args(rest)
    if known.config:
        raise SystemExit("apply：--config 由設定檔的 a0346.base config 指定，-- 後面不要給")
    run = Path(known.run).absolute()
    out = Path(known.out).absolute()
    label = dc["label"] + suffix
    vdir = out / label
    if vdir.exists():
        raise SystemExit(f"{vdir} 已經存在：每次輸出要新的 --suffix")
    cdir = out / "a0346_configs"
    cdir.mkdir(parents=True, exist_ok=True)
    cfile = cdir / f"{dc['label']}{suffix}.json"
    if cfile.exists():
        raise SystemExit(f"{cfile} 已經存在：每次輸出要新的 --suffix")
    base = {**dc["base cfg"], "label": dc["label"],
            "note": f"typed_exclusion apply：{dc['base path'].name} 原封不動、只換 label（拼列＋R7 與排除另外做）"}
    cfile.write_text(json.dumps(base, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    e86 = dc["e86"]
    prof = look = gq = None
    if e86 is not None:
        prof = r7.load_profile(resolve(e86["profile"]).absolute(), e86["profile sha256"])
        look = canon_lookup(str(run / "canon/player/canon.json"))
        gq = g.games_per_question(run)
    orig = amod.AssignPlayer
    recs: list[dict] = []
    fix_rec: list[dict] = []

    class TypedAssign(orig):  # 上傳的 AssignPlayer 之後：拼列＋R7（或只到 s-norm 的底），再照題型校準的排除
        def predict(self, inp, _recs=recs):
            res = orig.predict(self, inp)
            inner = self.member
            if not isinstance(inner, amod.SnormPlayer):
                raise SystemExit("只設計在 s-norm 之後（設定的 k 不能是 0）")
            fus, k = inner.member, inner.k
            fres = fus.predict(inp)
            new = {}
            for p, (cands, qids, s) in res.items():
                fc, fq, fp = fres[p]
                if list(fc) != list(cands) or list(fq) != list(qids):
                    raise SystemExit(f"{p}：融合和最後分數的候選或題目順序不同")
                if self.decisions.get(p, {}).get("assigned"):
                    raise SystemExit(f"{p}：整池指派的開關開了（{self.decisions[p]}）")
                S = np.asarray(s, dtype=np.float64)
                if not np.array_equal(amod.snorm_scores(np.asarray(fp, np.float64), k), S):
                    raise SystemExit(f"{p}：最後分數不等於 snorm(F′)")
                qs = inp.questions[p]
                if [q.question_id for q in qs] != list(qids):
                    raise SystemExit(f"{p}：題目順序和最後分數不同")
                kq = np.array([len(q.sgfs) for q in qs])
                if e86 is not None:
                    lay = e86_layer(self, inp, p, cands, qids, fp, k, e86, prof, look, gq, fix_rec)
                    if not np.array_equal(lay["ng"], kq):
                        raise SystemExit(f"{p}：canon 檔的盤數和題目的盤數不同")
                    G0, Fspl, blk = lay["G0"], lay["Fspl"], lay["blk"]
                else:
                    G0, Fspl, blk = S, np.asarray(fp, np.float64), {}
                setting = dc["pools"][p]
                if setting is None:
                    G, logg = G0, None
                else:
                    logg = typed_decode(Fspl, float(setting["T"]), kq, table_of(setting), int(setting["iters"]),
                                        float(setting["damp"]))
                    G = G0 + logg
                _recs.append({"pool": p, "cands": list(cands), "qids": list(qids), "G0": G0, "G": G, "Fspl": Fspl,
                              "logg": logg, "kq": kq, "k": k, "blk": blk, "assign": dict(self.decisions.get(p, {}))})
                new[p] = (cands, qids, G)
            return new

    amod.AssignPlayer = TypedAssign
    try:
        rc = R.run_variant([*rest, "--config", str(cfile)], R.FIX["s_coef"], R.FIX["dm_coef"], suffix, expect_identical)
    finally:
        amod.AssignPlayer = orig
    rep_f = vdir / "variant.json"
    if not rep_f.exists():
        say(f"FAIL：沒有 {rep_f}")
        return rc or 1
    rep = json.loads(rep_f.read_text(encoding="utf-8"))
    if [r["pool"] for r in recs] != list(POOLS):
        raise SystemExit(f"每池應該剛好一筆紀錄，拿到 {[r['pool'] for r in recs]}")
    got = A.read_upload(Path(rep["file"]))
    cmp_file = rep.get("compare file") or None
    cmp_rows = A.read_upload(Path(cmp_file)) if cmp_file and Path(cmp_file).exists() else None
    pools, arrays, ok_all = {}, {}, True
    for r in recs:
        p, cands, qids, G, G0 = r["pool"], r["cands"], r["qids"], r["G"], r["G0"]
        setting = dc["pools"][p]
        want = [[cands[j] for j in row] for row in top5(G)]
        base_rows = [[cands[j] for j in row] for row in top5(G0)]
        csv_ok = all(got[q] == want[i] for i, q in enumerate(qids))
        st = change_stats(G0, G, r["kq"])
        blk = {"題數": len(qids), "候選數": len(cands), "每題盤數的題數": {str(k): int((r["kq"] == k).sum()) for k in KG},
               "s-norm k": r["k"], "整池指派的開關": r["assign"], "設定": setting, "底": dc["base"], "拼列＋R7 層": r["blk"],
               "改了第 1 名的題數（對底的最後分數）": st["changed"], "改動統計": st,
               "改了前 5 名（名單或順序）的題數": sum(w != b for w, b in zip(want, base_rows)),
               "CSV 逐列＝最後的前 5 名": csv_ok,
               "sha256": {"底的最後分數 G0": sha_array(G0), "F′（拼列）": sha_array(r["Fspl"]), "G": sha_array(G)}}
        ok = csv_ok and all(v for kk, v in r["blk"].items() if kk.endswith("(bitwise)"))
        if setting is None:
            blk["off：底的最後分數本身（同一個物件）"] = G is G0
            ok &= G is G0
        else:
            blk["規則 R5（真題改動量）"] = rule_r5(st, float(setting["rule R5 sim mean top-1 changes"]))
            blk["sha256"]["log g"] = sha_array(r["logg"])
            if enforce_r5 and not blk["規則 R5（真題改動量）"]["過"]:
                from aicup_go.common.repro import new_weights

                if new_weights():
                    print(f"提醒（AICUP_GO_NEW_WEIGHTS=1，繼續執行）：{p} 的 R5 {blk['規則 R5（真題改動量）']}",
                          file=sys.stderr, flush=True)
                else:
                    ok = False
        if cmp_rows is not None:
            diff = [q for q in qids if got[q] != cmp_rows.get(q)]
            blk["和 --compare 不同的列"] = len(diff)
            blk["和 --compare 第 1 名不同的題數"] = sum(got[q][0] != cmp_rows.get(q, [None])[0] for q in qids)
            if setting is None:
                ok &= not diff
        ok_all &= ok
        pools[p] = blk
        arrays.update({f"{p}__G0": G0, f"{p}__Fspl": r["Fspl"], f"{p}__kq": r["kq"],
                       f"{p}__cands": np.array(cands), f"{p}__qids": np.array(qids)})
    ident = rep.get("byte-identical to the compare file")
    man = {"apply": "照題型校準的排除，疊在 readout_fix_a variant（official_check variant＋修正包 A）"
                          + ("＋拼列＋R7" if dc["base"] == "v14-gate" else "") + " 上",
           "label": label, "config": str(dcfg_path), "config sha256": sha256(dcfg_path), "設定": dc["raw"],
           "official_check config (base, label only changed)": str(cfile), "official_check 參數": rest, "file": rep["file"], "sha256": rep["sha256"],
           "compare file": cmp_file, "和 --compare 逐位相同": ident, "每池": pools, "核對都過": bool(ok_all),
           "規則 R5 擋": enforce_r5, "fused_scores.npz 的 __final": "最後分數（排除之後；底的最後分數在 a0346.npz 的 <池>__G0）"}
    if all(v is None for v in dc["pools"].values()):
        man["自我核對（兩池 off）"] = "和 --compare 逐位相同" if ident is True else "和 --compare 不同"
    (vdir / "a0346.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    np.savez(vdir / "a0346.npz", **arrays)
    for p, b in pools.items():
        say(f"{label} {p}：{'off' if dc['pools'][p] is None else '排除'}；改第 1 名 {b['改了第 1 名的題數（對底的最後分數）']}、"
            f"前 5 名 {b['改了前 5 名（名單或順序）的題數']} 題；CSV 核對 {b['CSV 逐列＝最後的前 5 名']}"
            + (f"；規則 R5 {b['規則 R5（真題改動量）']}" if "規則 R5（真題改動量）" in b else "")
            + (f"；和 --compare 不同 {b['和 --compare 不同的列']} 列" if "和 --compare 不同的列" in b else ""))
    say(f"{label}：{rep['file']} sha256 {rep['sha256'][:12]}；和 --compare 逐位相同 {ident}")
    if not ok_all:
        say("FAIL：核對不符（見 a0346.json）")
        return 1
    if rc:
        say(f"FAIL（readout_fix_a variant 回傳 {rc}）")
    return rc


def cmd_apply(a, rest: list[str]) -> int:
    if not rest:
        raise SystemExit("apply：official_check variant 的參數放在 -- 後面")
    return run_apply(resolve(a.config), rest, a.suffix, a.expect_identical, not a.no_rule_r5)


# ---- main ------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    rest: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ap_ = sub.add_parser("apply", help="readout_fix_a variant＋（拼列＋R7）＋排除，寫上傳檔；official_check variant 的參數放在 -- 後面")
    ap_.add_argument("--config", required=True, help="設定檔，例如 configs/player_variants/test_v1/v16_qpl_typed.json")
    ap_.add_argument("--suffix", default="-fixA", help="輸出資料夾的標籤後綴（每次要新的；寫成 --suffix=<後綴>）")
    ap_.add_argument("--expect-identical", action="store_true", help="和 --compare 不是逐位相同就回傳失敗")
    ap_.add_argument("--no-rule-r5", action="store_true", help="規則 R5（真題改動量）超出範圍也不算失敗（照樣記在 a0346.json）")
    a = ap.parse_args(argv)
    return cmd_apply(a, rest)


if __name__ == "__main__":
    raise SystemExit(main())
