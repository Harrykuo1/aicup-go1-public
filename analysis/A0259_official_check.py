"""Member score matrices, fusion and leave-games-out checks for the player-identification upload.

Members are rebuilt from the upload run's settings and checked against its manifest.
  recheck   every member's scores on the official questions (recheck_scores.npz) vs the upload
  variant   re-fuse them with per-pool weights and extra members -> upload CSV, fused_scores.npz
  logo      leave-games-out on the official candidates -> per-member matrices and logo.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

POOLS = ("pub", "priv")
RUN = "runs/20261119-162637_player-v2"
SCRIPT = "scripts/run_player_v2.sh"
PACKAGE = "configs/player_packages/pkg13.json"
GPU_METHODS = {"tokseq-ens", "tokseq-lr", "level-lr", "tokseq", "pa", "persona"}
WARM_METHODS = {"shapes", "response-pairs", "order-pairs", "rhythm"}  # cache in the parent before forking (rhythm: its own Pool cannot run in a daemon worker)
NOTE = "diagnostic only: one question per candidate, made of the candidates' own games"
RECHECK_RULE = ("on the same hardware, more than 2 questions whose top five differ from the upload "
                "-> find the member that differs")
START_KEYS = ("commit", "v2 folder", "version", "mode", "original rows", "weights", "tokseq",
              "lr", "level", "kg2", "kg", "hd", "khead")


def say(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---- the upload's members ------------------------------------------------------------------------

def start_args(run: Path) -> dict[str, str]:
    """The first line of the run's ``start.txt``: ``key value; key value; ...``."""
    line = (run / "start.txt").read_text(encoding="utf-8").splitlines()[0]
    out: dict[str, str] = {}
    for part in line.split("; "):
        key = next((k for k in START_KEYS if part.startswith(k + " ")), None)
        if key is None or key in out:
            raise SystemExit(f"start.txt: cannot read {part[:60]!r}")
        out[key] = part[len(key) + 1:]
    missing = [k for k in START_KEYS if k not in out]
    if missing:
        raise SystemExit(f"start.txt: no {missing}")
    return out


def upload_spec(run: Path, script: Path) -> tuple[dict, dict[str, str]]:
    """The ``--params`` JSON the upload's ``submit.make`` got: ``run_player_v2.sh``'s PARAMS block
    run as it is, on start.txt's arguments (paths under ``--run``)."""
    text = script.read_text(encoding="utf-8")
    code = text.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    const = {}
    for k in ("PA", "TS", "NET2"):
        m = re.search(rf"^{k}=(\S+)$", text, re.MULTILINE)
        if not m:
            raise SystemExit(f"{script}: no {k}=")
        const[k] = m.group(1)
    a = start_args(run)
    if a["tokseq"] == "ens16":
        raise SystemExit("TOKSEQ ens16 needs the script's ENS16 list (not supported here)")
    argv = [const["PA"], const["TS"], const["NET2"], a["mode"], a["weights"], a["tokseq"], "",
            a["lr"], a["level"], a["kg"], a["hd"], str(run / "canon/player/canon.json"), a["kg2"],
            str(run / "kg/features.npz"), a["khead"]]
    # the block in a fresh interpreter, as the batch runs it (python3 - <args>), from the repo root
    r = subprocess.run([sys.executable, "-", *argv], input=code, capture_output=True, text=True,
                       cwd=ROOT, check=False)
    if r.returncode:
        raise SystemExit(f"{script}'s PARAMS block failed: {r.stderr.strip()[-2000:]}")
    return json.loads(r.stdout), a


def unpack(spec: dict) -> tuple[dict, int, list[dict], list[float]]:
    """assign-player(snorm-player(fusion-player(members))) -> its settings, k, members, weights."""
    assign = {k: v for k, v in spec.items() if k != "members"}
    (cprime,) = spec["members"]
    if cprime["method"] != "snorm-player":
        raise SystemExit(f"expected snorm-player inside assign-player, got {cprime['method']}")
    (fusion,) = cprime["params"]["members"]
    if fusion["method"] != "fusion-player":
        raise SystemExit(f"expected fusion-player, got {fusion['method']}")
    return assign, int(cprime["params"].get("k", 10)), fusion["params"]["members"], \
        [float(w) for w in fusion["params"]["weights"]]


def member_name(m: dict) -> str:
    """Package 13's name of an upload member (configs/player_packages/pkg13.json)."""
    meth, p = m["method"], m.get("params", {})
    if meth == "tokseq-ens":
        return "tokseq"
    if meth == "tokseq-lr":
        return f"lr-L{len(p['checkpoints'])}"
    if meth == "kg-lr":
        c = float(p.get("C", 10.0))
        if p.get("parts") == ["dev_open", "dev_mid"]:
            return f"kg-dev-c{c:g}"
        return "kg-lr" if c == 10.0 else f"kg-lr-c{c:g}"
    if meth == "kg-head":
        mm = re.search(r"_player_(g48t?-[a-z0-9]+)-final", p["checkpoint"])
        return f"{mm.group(1)}-lr" if mm else f"khead-{p['head']}"
    return meth


def remap(members: list[dict], pairs: list[str]) -> list[str]:
    """Tests only: a missing checkpoint path that starts with OLD is moved under NEW when that file exists."""
    done = []
    rules = [p.split("=", 1) for p in pairs]

    def fix(path: str) -> str:
        if Path(path).exists():
            return path
        for old, new in rules:
            if path.startswith(old) and Path(new + path[len(old):]).exists():
                done.append(f"{path} -> {new + path[len(old):]}")
                return new + path[len(old):]
        return path

    for m in members:
        if m.get("checkpoint"):
            m["checkpoint"] = fix(m["checkpoint"])
        p = m.get("params", {})
        if isinstance(p.get("checkpoint"), str):
            p["checkpoint"] = fix(p["checkpoint"])
        if isinstance(p.get("checkpoints"), list):
            p["checkpoints"] = [fix(c) for c in p["checkpoints"]]
    return done


_SHA: dict[str, str] = {}


def sha(path: str | Path) -> str:
    """SHA-256 of a file (remembered); "missing" when there is no such file."""
    from aicup_go.common.runs import sha256_file

    key = str(Path(path).resolve())
    if key not in _SHA:
        _SHA[key] = sha256_file(path) if Path(path).exists() else "missing"
    return _SHA[key]


def check_manifest(assign: dict, k: int, members: list[dict], weights: list[float],
                   man: dict) -> list[str]:
    """Differences between the rebuilt member list and what the upload's manifest recorded."""
    bad = []
    mp = man["params"]
    for key in ("mode", "min_distinct", "min_mutual"):
        want = mp.get(key)
        got = assign.get(key, {"min_distinct": 0.97, "min_mutual": 0.92}.get(key))
        if want != got:
            bad.append(f"assign {key}: manifest {want}, rebuilt {got}")
    if mp["member"].get("k") != k:
        bad.append(f"snorm k: manifest {mp['member'].get('k')}, rebuilt {k}")
    fm = mp["member"]["member"]
    if [float(w) for w in fm["weights"]] != weights:
        bad.append(f"weights: manifest {fm['weights']}, rebuilt {weights}")
    if len(fm["members"]) != len(members):
        return bad + [f"{len(fm['members'])} members in the manifest, {len(members)} rebuilt"]
    for i, (m, mm) in enumerate(zip(members, fm["members"])):
        p, tag = m.get("params", {}), f"member {i} {member_name(m)}"
        if mm["method"] != m["method"]:
            bad.append(f"{tag}: method {mm['method']} vs {m['method']}")
            continue
        ck = m.get("checkpoint") or p.get("checkpoint")
        if ck and mm.get("checkpoint_sha256") != sha(ck):
            bad.append(f"{tag}: checkpoint {ck} SHA-256 differs")
        if "checkpoints" in p and mm.get("checkpoint_sha256") != [sha(c) for c in p["checkpoints"]]:
            bad.append(f"{tag}: checkpoints' SHA-256 differ")
        if "features" in p and mm.get("features_sha256") != sha(p["features"]):
            bad.append(f"{tag}: features {p['features']} SHA-256 differs")
        for key in ("head", "C", "parts", "order", "rel_weight", "abs_context", "view", "a1", "a2"):
            if key in p and key in mm and mm[key] != p[key]:
                bad.append(f"{tag}: {key} {mm[key]} vs {p[key]}")
    return bad


def check_package(members: list[dict], weights: list[float], package: Path) -> list[str]:
    pk = json.loads(package.read_text(encoding="utf-8"))["weights"]
    bad, seen = [], set()
    for m, w in zip(members, weights):
        n = member_name(m)
        seen.add(n)
        if abs(float(pk.get(n, 0.0)) - w) > 1e-12:
            bad.append(f"{n}: weight {w}, {package.name} {pk.get(n)}")
    bad += [f"{n}: in {package.name} at {v}, not in the upload" for n, v in pk.items()
            if n not in seen and float(v) != 0]
    return bad


def build_member(m: dict, role: str):
    """The registry's object, called as ``bench.run``'s ``members()`` calls it."""
    from aicup_go.bench.run import check_checkpoint_role, method_registry

    if m.get("checkpoint") and role != "any":
        check_checkpoint_role(m["checkpoint"], role)
    nested = "members" in m.get("params", {})
    sub = argparse.Namespace(params=json.dumps(m.get("params", {})), checkpoint=m.get("checkpoint"),
                             layer="dev", runs="runs",
                             role=role if nested or role != "any" else None)
    return method_registry()[m["method"]](sub)


def prepare(a) -> dict:
    """The upload's members, checked; ``a.run`` and ``a.script`` resolved from the repo root."""
    run = Path(a.run).resolve()
    spec, sargs = upload_spec(run, ROOT / a.script)
    assign, k, members, weights = unpack(spec)
    remapped = remap(members, a.remap)
    names = [member_name(m) for m in members]
    if len(set(names)) != len(names):
        raise SystemExit(f"member names collide: {names}")
    problems = []
    man = Path(a.manifest) if a.manifest else run / "submissions/player" / \
        f"{sargs['version']}-added/manifest.json"
    if man.exists():
        problems += check_manifest(assign, k, members, weights,
                                   json.loads(man.read_text(encoding="utf-8")))
    elif not a.no_manifest:
        raise SystemExit(f"{man}: no manifest (give --manifest or --no-manifest)")
    problems += check_package(members, weights, ROOT / a.package)
    for x in problems:
        say("CHECK", x)
    if problems and not a.allow_mismatch:
        raise SystemExit(f"{len(problems)} differences from the upload's manifest or package")
    keep = [i for i, w in enumerate(weights) if w != 0 or a.with_zero]
    want = set(a.members.split(",")) if a.members else None
    skip = set(a.skip.split(",")) if a.skip else set()
    if want and not want <= set(names):
        raise SystemExit(f"--members: unknown {sorted(want - set(names))}; names are {names}")
    keep = [i for i in keep if (want is None or names[i] in want) and names[i] not in skip]
    return {"run": run, "spec": spec, "start": sargs, "assign": assign, "k": k,
            "members": members, "weights": weights, "names": names, "keep": keep,
            "manifest": str(man), "manifest problems": problems, "remapped": remapped}


def cap_gpu(a) -> None:
    """``--gpu-mib``: called right before the first GPU work (never before forking workers)."""
    if not getattr(a, "gpu_mib", 0):
        return
    import torch

    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory / 2**20
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_mib / total))


def free_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


# ---- ids, ranks ----------------------------------------------------------------------------------

def official_id(x: str) -> str:
    """``pub_q_v2-0001`` (submit.v2 relabel) -> ``pub2_q_0001``; any other id unchanged."""
    from aicup_go.submit.v2 import _RELABELED, official

    return official(x) if _RELABELED.match(x) else x


def ranks_of(s: np.ndarray, t: np.ndarray) -> np.ndarray:
    """1-based rank of column t[i] in row i; ties: the lower candidate index first (the upload's
    ``bench.run.to_predictions`` rule)."""
    st = s[np.arange(len(t)), t][:, None]
    idx = np.arange(s.shape[1])[None, :]
    return 1 + (s > st).sum(axis=1) + ((s == st) & (idx < t[:, None])).sum(axis=1)


def task_score(r: np.ndarray) -> np.ndarray:
    return np.where(r <= 5, np.exp(-(r - 1.0)), 0.0)


def top1_of(s: np.ndarray) -> np.ndarray:
    return np.argmax(s, axis=1)  # the first maximum: the lower index on ties


def fuse_matrix(z: dict[str, np.ndarray], w: dict[str, float], k: int | None) -> np.ndarray:
    """Weighted sum of z-scored members (in ``w``'s order), then ``snorm_scores(k)``."""
    from aicup_go.player.assign import snorm_scores

    s = sum(v * z[m] for m, v in w.items() if v)
    return snorm_scores(s, k) if k else s


# ---- recheck -------------------------------------------------------------------------------------

class Replay:
    """A fusion member that returns saved scores (the upload's fusion classes on them)."""

    task = "player"
    needs_training_data = False

    def __init__(self, res: dict) -> None:
        self.res = res

    def params(self) -> dict:
        return {}

    def predict(self, inp) -> dict:
        return {p: self.res[p] for p in inp.candidates}


def read_upload(path: Path) -> dict[str, list[str]]:
    """question id -> top five, ids in the canon (relabeled) form; a combined 1,600-row file's
    ``pub2_`` rows are relabeled, its original rows dropped."""
    import csv

    from aicup_go.submit.v2 import _ADDED, relabeled

    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            q, top = r["question_id"], [r[f"top_{i}"] for i in range(1, 6)]
            m = _ADDED.match(q)
            if m:
                pool = m[1]
                q = relabeled(q, pool, "q")
                top = [relabeled(c, pool, "p") for c in top]
            out[q] = top
    return out


def cmd_recheck(a) -> int:
    from aicup_go.bench.evaluate import EpisodeInput
    from aicup_go.bench.layout import candidates_file, player_test_file
    from aicup_go.bench.run import to_predictions
    from aicup_go.common.repro import env_snapshot, seed_everything
    from aicup_go.player.assign import AssignPlayer, SnormPlayer
    from aicup_go.player.fusion import ScoreFusion, zscore_rows
    from aicup_go.submit.formats import read_candidates, read_questions

    seed_everything(0, deterministic=True)  # as submit.make, before any CUDA work
    cap_gpu(a)
    P = prepare(a)
    run, out = P["run"], Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    canon = run / "canon/player"
    qs = {p: read_questions(canon / player_test_file(p)) for p in POOLS}
    cs = {p: read_candidates(canon / candidates_file(p)) for p in POOLS}
    upload = Path(a.upload) if a.upload else run / "submissions/player" / \
        f"{P['start']['version']}-added/player_{P['start']['version']}-added.csv"
    if not upload.exists():
        raise SystemExit(f"{upload}: no upload file (give --upload)")
    up = read_upload(upload)
    res: dict[str, dict] = {}  # name -> pool -> (cands, qids, float64 scores)
    secs = {}
    t0 = time.time()
    for i in P["keep"]:
        name = P["names"][i]
        if a.yield_file and Path(a.yield_file).exists():
            say(f"{a.yield_file} exists: stop before {name}")
            return 3
        t = time.time()
        member = build_member(P["members"][i], a.role)
        res[name] = {}
        for p in POOLS:  # one pool at a time (submit.make.predictions)
            cands, qids, s = member.predict(EpisodeInput({p: qs[p]}, {p: cs[p]}))[p]
            s = np.asarray(s, dtype=np.float64)
            if s.shape != (len(qs[p]), len({g.player_id for g in cs[p]})) \
                    or not np.isfinite(s).all():
                raise SystemExit(f"{name} {p}: scores of shape {s.shape} or not finite")
            res[name][p] = (list(cands), list(qids), s)
        del member
        free_gpu()
        secs[name] = round(time.time() - t, 1)
        say(f"{name}: {secs[name]} s (total {time.time() - t0:.0f} s)")
    names = list(res)
    w = {n: P["weights"][P["names"].index(n)] for n in names}
    arrays: dict[str, np.ndarray] = {}
    report: dict = {"rule": RECHECK_RULE, "upload": str(upload), "upload sha256": sha(upload),
                    "members": w, "left out (weight 0 or not asked)":
                    [n for i, n in enumerate(P["names"]) if i not in P["keep"]],
                    "member seconds": secs, "pools": {}}
    full = {i for i, x in enumerate(P["weights"]) if x != 0} <= set(P["keep"])
    report["all non-zero members"] = full
    for p in POOLS:
        cands, qids = res[names[0]][p][0], res[names[0]][p][1]
        for n in names:
            if res[n][p][0] != cands or res[n][p][1] != qids:
                raise SystemExit(f"{n} {p}: candidates or questions differ from {names[0]}")
            arrays[f"{p}__{n}"] = res[n][p][2]  # float64: variant rebuilds the upload exactly
        arrays[f"{p}__cands"], arrays[f"{p}__qids"] = np.array(cands), np.array(qids)
        # (a) the upload's classes on the saved member scores
        fusion = ScoreFusion([Replay(res[n]) for n in names], [w[n] for n in names], names)
        ap = AssignPlayer(SnormPlayer(fusion, "fusion-player", P["k"]), "snorm-player",
                          **P["assign"])
        inp = EpisodeInput({p: qs[p]}, {p: cs[p]})
        pa = to_predictions("player", ap.predict(inp))
        # (b) the same fusion recomputed directly (z-scores, weighted sum, s-norm), own ranking code
        z = {n: zscore_rows(res[n][p][2]) for n in names}
        fused = fuse_matrix(z, w, None)
        sn = fuse_matrix(z, w, P["k"])
        order = np.argsort(-sn, axis=1, kind="stable")[:, :5]
        pb = {q: [cands[j] for j in order[i]] for i, q in enumerate(qids)}
        shifted = np.argsort(-np.roll(sn, 1, axis=1), axis=1, kind="stable")[:, :5]
        pshift = {q: [cands[j] for j in shifted[i]] for i, q in enumerate(qids)}
        arrays[f"{p}__fused"], arrays[f"{p}__snorm"] = fused, sn
        miss = [q for q in qids if q not in up]
        if miss:
            raise SystemExit(f"{p}: {len(miss)} questions not in {upload} (e.g. {miss[:3]})")

        def cmp(pred: dict, qids: list = qids) -> dict:
            diff = [q for q in qids if pred[q] != up[q]]
            return {"questions": len(qids), "top-5 same": len(qids) - len(diff),
                    "top-5 differ": len(diff),
                    "top-1 same": sum(pred[q][0] == up[q][0] for q in qids),
                    "top-5 as sets same": sum(set(pred[q]) == set(up[q]) for q in qids),
                    "differing questions": diff[:50]}

        col = {c: j for j, c in enumerate(cands)}
        up_top1 = np.array([col[up[q][0]] for q in qids])
        report["pools"][p] = {
            "upload classes (fusion, s-norm, assign) vs upload file": cmp(pa),
            "direct recomputation vs upload file": cmp(pb),
            "upload classes vs direct recomputation (top-5 same)": sum(pa[q] == pb[q] for q in qids),
            "assign switch": ap.decisions.get(p),
            "self-test: columns rolled by one vs upload file (top-5 same; ~0 expected)":
                sum(pshift[q] == up[q] for q in qids),
            "each member's top-1 = the file's top-1 (description only; the upload kept no member "
            "scores)": {n: round(float(np.mean(top1_of(res[n][p][2]) == up_top1)),
                                                   4) for n in names},
        }
        say(p, json.dumps({k_: ({kk: vv for kk, vv in v.items() if kk != "differing questions"}
                                if isinstance(v, dict) else v)
                           for k_, v in report["pools"][p].items() if "member" not in k_},
                          ensure_ascii=False))
    np.savez(out / "recheck_scores.npz", **arrays)
    report["scores file"] = str(out / "recheck_scores.npz")
    report["start"] = P["start"]
    report["manifest"], report["manifest problems"] = P["manifest"], P["manifest problems"]
    report["remapped (tests only)"] = P["remapped"]
    report["seconds"] = round(time.time() - t0)
    report["env"] = env_snapshot()
    (out / "recheck.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n",
                                      encoding="utf-8")
    d = sum(v["upload classes (fusion, s-norm, assign) vs upload file"]["top-5 differ"]
            for v in report["pools"].values())
    say(f"recheck: {d} questions whose top five differ from the upload file "
        f"(rule: {RECHECK_RULE}); all non-zero members: {full}")
    return 0


# ---- variant -------------------------------------------------------------------------------------

POOL_KEYS = {"pub": "pub", "pub2": "pub", "public": "pub",
             "priv": "priv", "priv2": "priv", "private": "priv"}
POOL_SETTINGS = {"weights", "heads", "matrices", "k", "mode", "min_distinct", "min_mutual"}


def variant_settings(cfg: dict, P: dict) -> tuple[str, dict]:
    """A config -> its label and, per pool, the members (the upload's in its order with their
    weights, then the extra heads), the s-norm k and the assign settings."""
    label = str(cfg.get("label", ""))
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", label):
        raise SystemExit(f"config label {label!r}: letters, digits, '.', '_' or '-'")
    bad = set(cfg) - POOL_SETTINGS - {"label", "pools", "note"}
    pools = {}
    for k, v in cfg.get("pools", {}).items():
        if k not in POOL_KEYS:
            raise SystemExit(f"{label}: pool {k!r} (pub2 or priv2)")
        pools[POOL_KEYS[k]] = v
        bad |= set(v) - POOL_SETTINGS
    if bad:
        raise SystemExit(f"{label}: unknown keys {sorted(bad)}")
    out = {}
    for p in POOLS:
        own = pools.get(p, {})
        weights = {**cfg.get("weights", {}), **own.get("weights", {})}
        heads = {**cfg.get("heads", {}), **own.get("heads", {})}
        unknown = set(weights) - set(P["names"])
        if unknown:
            raise SystemExit(f"{label} {p}: weights for {sorted(unknown)}, not upload members "
                             f"({P['names']}); extra K-heads go under 'heads'")
        members = []
        for n, w0 in zip(P["names"], P["weights"]):
            w = float(weights.get(n, w0))
            if w < 0:
                raise SystemExit(f"{label} {p}: weight {w} for {n}")
            if w:
                members.append({"name": n, "weight": w, "source": "recheck"})
        for h, v in heads.items():
            w, c = ((float(v["weight"]), float(v.get("C", 10.0))) if isinstance(v, dict)
                    else (float(v), 10.0))
            if w < 0 or c <= 0:
                raise SystemExit(f"{label} {p}: head {h} weight {w} C {c}")
            if w:
                members.append({"name": f"kg-head:{h}", "head": h, "C": c, "weight": w,
                                "source": "features"})
        # an extra member given as a score matrix of the official questions:
        # "matrices": {"name": {"file": npz with <pool>__scores/__cands/__qids, "weight": w}}
        for mname, v in {**cfg.get("matrices", {}), **own.get("matrices", {})}.items():
            w = float(v["weight"])
            if w < 0:
                raise SystemExit(f"{label} {p}: matrix {mname} weight {w}")
            if w:
                members.append({"name": f"matrix:{mname}", "file": str(v["file"]), "weight": w,
                                "source": "matrix"})
        if len(members) < 2:
            raise SystemExit(f"{label} {p}: a fusion needs two or more members")
        pick = {x: own.get(x, cfg.get(x)) for x in ("k", "mode", "min_distinct", "min_mutual")}
        k = pick["k"]
        assign = dict(P["assign"])
        for x in ("mode", "min_distinct", "min_mutual"):
            if pick[x] is not None:
                assign[x] = pick[x]
        out[p] = {"members": members, "k": P["k"] if k is None else int(k), "assign": assign}
    return label, out


def name_paths(path: Path, rules: list[str]) -> dict[str, str]:
    """``name=path`` lines (``#`` comments), paths remapped like ``--remap`` (tests only)."""
    out = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip() and not ln.lstrip().startswith("#"):
            n, c = (x.strip() for x in ln.split("=", 1))
            out[n] = c
    for old, new in (r.split("=", 1) for r in rules):
        out = {n: (new + c[len(old):] if not Path(c).exists() and c.startswith(old)
                   and Path(new + c[len(old):]).exists() else c) for n, c in out.items()}
    return out


def cmd_variant(a) -> int:
    from aicup_go.bench.evaluate import EpisodeInput
    from aicup_go.bench.layout import candidates_file, player_test_file
    from aicup_go.bench.run import to_predictions
    from aicup_go.common.repro import env_snapshot
    from aicup_go.player.assign import AssignPlayer, SnormPlayer
    from aicup_go.player.fusion import ScoreFusion
    from aicup_go.player.kg_head import KHeadCached
    from aicup_go.submit.formats import read_candidates, read_questions, write_player_submission
    from aicup_go.submit.v2 import combine
    from aicup_go.submit.validate import validate_player_submission

    P = prepare(a)
    canon = P["run"] / "canon/player"
    qs = {p: read_questions(canon / player_test_file(p)) for p in POOLS}
    cs = {p: read_candidates(canon / candidates_file(p)) for p in POOLS}
    cands = {p: sorted({g.player_id for g in cs[p]}) for p in POOLS}
    qids = {p: [q.question_id for q in qs[p]] for p in POOLS}
    rz = np.load(Path(a.recheck) / "recheck_scores.npz", allow_pickle=False)
    for p in POOLS:
        if list(rz[f"{p}__cands"]) != cands[p] or list(rz[f"{p}__qids"]) != qids[p]:
            raise SystemExit(f"{a.recheck}: {p} candidates or questions are not the canon files'")
    settings = [variant_settings(json.loads(Path(c).read_text(encoding="utf-8")), P)
                for c in a.config]
    labels = [lb for lb, _ in settings]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"labels repeat: {labels}")
    out = Path(a.out)
    for lb in labels:
        if (out / lb).exists():
            raise SystemExit(f"{out / lb} exists: every variant gets a new label")
    # the extra heads, each read once (KHeadCached as in the upload), kept for later variants
    need = sorted({(m["head"], m["C"]) for _, st in settings for p in POOLS
                   for m in st[p]["members"] if m["source"] == "features"})
    heads: dict[tuple[str, float], dict[str, np.ndarray]] = {}
    if need:
        if not a.features:
            raise SystemExit("extra heads need --features (a kg_head cache file)")
        ck = name_paths(ROOT / a.heads_list, a.remap)
        fsha = sha(a.features)
        (out / "heads").mkdir(parents=True, exist_ok=True)
        for h, c in need:
            f = out / "heads" / f"{fsha[:12]}_{h}_C{c:g}.npz"
            if f.exists():
                with np.load(f, allow_pickle=False) as z:
                    heads[(h, c)] = {p: z[p] for p in POOLS}
                continue
            if h not in ck:
                raise SystemExit(f"head {h}: no checkpoint in {a.heads_list}")
            t = time.time()
            m = KHeadCached(features=a.features, head=h, checkpoint=ck[h], C=c, threads=1)
            heads[(h, c)] = {}
            for p in POOLS:
                got_c, got_q, s = m.predict(EpisodeInput({p: qs[p]}, {p: cs[p]}))[p]
                if list(got_c) != cands[p] or list(got_q) != qids[p]:
                    raise SystemExit(f"head {h} {p}: candidates or questions out of order")
                heads[(h, c)][p] = np.asarray(s, dtype=np.float64)
            np.savez(f, **heads[(h, c)], checkpoint=np.array(ck[h]),
                     checkpoint_sha256=np.array(sha(ck[h])), features_sha256=np.array(fsha))
            del m
            say(f"head {h} (C {c:g}): {time.time() - t:.1f} s")
    compare = read_upload(Path(a.compare)) if a.compare else None
    if a.compare_added is None:  # the run's own -added file (for the byte comparison below)
        v = P["start"]["version"]
        f = P["run"] / "submissions/player" / f"{v}-added/player_{v}-added.csv"
        a.compare_added = str(f) if f.exists() else ""
    order = [q for p in POOLS for q in qids[p]]
    all_q = [q for p in POOLS for q in qs[p]]
    summary = {}
    for lb, st in settings:
        vdir = out / lb
        (vdir / "added").mkdir(parents=True)
        preds: dict = {}
        arrays: dict[str, np.ndarray] = {}
        rep: dict = {"label": lb, "note": "a fusion variant", "pools": {}}
        for p in POOLS:
            reps, ws, names = [], [], []
            for m in st[p]["members"]:
                if m["source"] == "recheck":
                    if f"{p}__{m['name']}" not in rz.files:
                        raise SystemExit(f"{lb} {p}: {a.recheck} has no {m['name']} (recheck it, "
                                         "or give it weight 0)")
                    s = np.asarray(rz[f"{p}__{m['name']}"], dtype=np.float64)
                elif m["source"] == "matrix":  # a score matrix from the config's "matrices"
                    with np.load(m["file"], allow_pickle=False) as zm:
                        if list(zm[f"{p}__cands"]) != cands[p] or list(zm[f"{p}__qids"]) != qids[p]:
                            raise SystemExit(f"{lb} {p}: {m['file']}'s candidates or questions are "
                                             "not the canon files'")
                        s = np.asarray(zm[f"{p}__scores"], dtype=np.float64)
                    if not np.isfinite(s).all():
                        raise SystemExit(f"{lb} {p}: {m['file']} has non-finite scores")
                    rep.setdefault("matrices", {})[m["name"]] = {"file": m["file"], "sha256": sha(m["file"])}
                else:
                    s = heads[(m["head"], m["C"])][p]
                reps.append(Replay({p: (cands[p], qids[p], s)}))
                ws.append(m["weight"])
                names.append(m["name"])
            fusion = ScoreFusion(reps, ws, names)  # the upload's classes, in the upload's order
            inner = (SnormPlayer(fusion, "fusion-player", st[p]["k"]) if st[p]["k"] else fusion)
            ap = AssignPlayer(inner, "snorm-player" if st[p]["k"] else "fusion-player",
                              **st[p]["assign"])
            inp = EpisodeInput({p: qs[p]}, {p: cs[p]})
            res = ap.predict(inp)
            preds.update(to_predictions("player", res))
            arrays[f"{p}__fused"] = fusion.predict(inp)[p][2]
            arrays[f"{p}__final"] = np.asarray(res[p][2], dtype=np.float64)
            arrays[f"{p}__cands"], arrays[f"{p}__qids"] = np.array(cands[p]), np.array(qids[p])
            rep["pools"][p] = {"members": dict(zip(names, ws)), "k": st[p]["k"],
                               "assign": {**st[p]["assign"], **ap.decisions.get(p, {})}}
            if compare:
                rep["pools"][p]["vs compare file"] = {
                    "top-5 differ": sum(preds[q] != compare[q] for q in qids[p]),
                    "top-1 differ": sum(preds[q][0] != compare[q][0] for q in qids[p])}
        added = vdir / "added" / f"player_{lb}-added.csv"
        write_player_submission(added, preds, order)
        errors = validate_player_submission(added, all_q, {p: set(cands[p]) for p in POOLS})
        if errors:
            raise SystemExit(f"{added} failed validation: {errors[:5]}")
        combined = vdir / f"player_{lb}.csv"
        man = combine(Path(a.v2_dir), Path(a.original), added, combined)
        np.savez(vdir / "fused_scores.npz", **arrays)
        rep.update({"file": str(combined), "sha256": man["sha256"], "added": str(added),
                    "added sha256": sha(added), "original": man["original"],
                    "compare file": a.compare,
                    "byte-identical to the compare file": (sha(combined) == sha(a.compare)
                                                           if a.compare else None),
                    "added byte-identical to --compare-added": (sha(added) == sha(a.compare_added)
                                                                 if a.compare_added else None),
                    "recheck": str(a.recheck), "features": a.features,
                    "features sha256": sha(a.features) if a.features else None,
                    "env": env_snapshot()})
        (vdir / "variant.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
        summary[lb] = {p: rep["pools"][p].get("vs compare file") for p in POOLS}
        say(f"{lb}: {combined} sha256 {man['sha256'][:12]}; vs {a.compare}: "
            f"{json.dumps(summary[lb])}; byte-identical {rep['byte-identical to the compare file']}"
            f"; added byte-identical {rep['added byte-identical to --compare-added']}")
    return 0


# ---- logo: the fake questions --------------------------------------------------------------------

G: dict = {}  # module state the forked workers read: games, order, splits, members


def split_names(folds: list[int], ks: list[int], nsplits: int) -> list[str]:
    out = [f"k1f{f}" for f in folds] if 1 in ks else []
    return out + [f"k{k}s{s}" for k in ks if k != 1 for s in range(nsplits)]


def query_positions(name: str, n: int, games: int = 10) -> np.ndarray:
    """(n, k) game positions (game id order) of each candidate's question."""
    m = re.fullmatch(r"k(\d+)([fs])(\d+)", name)
    if not m:
        raise SystemExit(f"split {name!r}: k1f<f> or k<k>s<s>")
    k, kind, v = int(m[1]), m[2], int(m[3])
    if kind == "f":
        if k != 1 or not 0 <= v < games:
            raise SystemExit(f"split {name}: folds are k=1, 0..{games - 1}")
        return np.full((n, 1), v, dtype=np.int64)
    if not 1 < k < games:
        raise SystemExit(f"split {name}: k in 2..{games - 1}")
    rng = np.random.default_rng(1000 * k + v)  # seed 1000*k + s; one permutation per candidate, in candidate order
    perm = np.stack([rng.permutation(games) for _ in range(n)])
    return perm[:, :k].astype(np.int64)


def pool_order(games: list) -> tuple[list[str], dict[str, list]]:
    by = defaultdict(list)
    for g in games:
        by[g.player_id].append(g)
    cands = sorted(by)
    return cands, {c: sorted(by[c], key=lambda g: g.game_id) for c in cands}


def pool_hash(pool: str, cands: list[str], by: dict) -> str:
    payload = [pool, [[official_id(c), [official_id(g.game_id) for g in by[c]]] for c in cands]]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def split_hash(ph: str, name: str, cands: list[str], by: dict, q: np.ndarray) -> str:
    payload = [ph, name, [[official_id(by[c][j].game_id) for j in q[i]] for i, c in enumerate(cands)]]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def setup_pools(games: dict[str, list], splits: list[str]) -> dict:
    """Per pool: the order, every split's question positions and hashes."""
    st = {"games": games, "order": {}, "q": {}, "hash": {}, "pool hash": {}}
    for p, gs in games.items():
        cands, by = pool_order(gs)
        n_g = {len(v) for v in by.values()}
        if n_g != {10}:
            raise SystemExit(f"{p}: candidates with {sorted(n_g)} games (10 each expected)")
        st["order"][p] = (cands, by)
        st["pool hash"][p] = pool_hash(p, cands, by)
        for s in splits:
            q = query_positions(s, len(cands))
            st["q"][(p, s)] = q
            st["hash"][(p, s)] = split_hash(st["pool hash"][p], s, cands, by, q)
    return st


def episode(pool: str, split: str):
    """The fake exam: candidate i's question = their games at the split's positions (in that
    order); the references = every other game, in the file's order."""
    from aicup_go.bench.evaluate import EpisodeInput
    from aicup_go.submit.formats import Question

    cands, by = G["order"][pool]
    q = G["q"][(pool, split)]
    held, qs = set(), []
    for i, c in enumerate(cands):
        gs = [by[c][j] for j in q[i]]
        held |= {id(g) for g in gs}
        qs.append(Question(f"{pool}_q_{i:04d}", tuple(g.sgf for g in gs),
                           tuple(g.color for g in gs)))
    refs = [g for g in G["games"][pool] if id(g) not in held]
    if len(refs) + sum(len(x) for x in q) != len(G["games"][pool]):
        raise ValueError(f"{pool} {split}: games lost")
    return EpisodeInput({pool: qs}, {pool: refs}), cands


def checked(name: str, pool: str, split: str, res: dict, cands: list[str]) -> np.ndarray:
    got_c, qids, s = res[pool]
    s = np.asarray(s, dtype=np.float64)
    if list(got_c) != cands or len(qids) != len(cands) or s.shape != (len(cands), len(cands)):
        raise ValueError(f"{name} {pool} {split}: candidates or questions out of order")
    if not np.isfinite(s).all():
        raise ValueError(f"{name} {pool} {split}: non-finite scores")
    return s


def _cpu_job(job):
    name, pool, split = job
    t = time.time()
    try:
        inp, cands = episode(pool, split)
        s = checked(name, pool, split, G["members"][name].predict(inp), cands)
        return name, pool, split, s.astype(np.float32), round(time.time() - t, 2), None
    except BaseException:  # noqa: BLE001 -- returned and reported; a lost job would hang the pool
        return name, pool, split, None, 0.0, traceback.format_exc()


class Store:
    """``scores/<member>.npz``: ``<pool>_<split>`` float32 matrices and ``hash_<pool>_<split>``."""

    def __init__(self, out: Path, keys: list[tuple[str, str]], hashes: dict) -> None:
        self.dir = out / "scores"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keys, self.hashes = keys, hashes
        self.buf: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
        self.extra: dict[str, dict] = defaultdict(dict)

    def done(self, name: str, n_ckpt: int | None = None) -> bool:
        f = self.dir / f"{name}.npz"
        if not f.exists():
            return False
        with np.load(f, allow_pickle=False) as z:
            for p, s in self.keys:
                if f"{p}_{s}" not in z or str(z[f"hash_{p}_{s}"]) != self.hashes[(p, s)]:
                    return False
            if n_ckpt is not None and int(z.get("n_checkpoints", -1)) != n_ckpt:
                return False
        return True

    def put(self, name: str, pool: str, split: str, s: np.ndarray) -> bool:
        self.buf[name][f"{pool}_{split}"] = np.asarray(s, dtype=np.float32)
        if len(self.buf[name]) == len(self.keys):
            self.write(name)
            return True
        return False

    def write(self, name: str) -> None:
        """Merged with the member's saved splits (pieces run with other splits keep theirs)."""
        f = self.dir / f"{name}.npz"
        arr = {}
        if f.exists():
            with np.load(f, allow_pickle=False) as z:
                arr = {k: z[k] for k in z.files}
        arr.update(self.buf.pop(name))
        for p, s in self.keys:
            arr[f"hash_{p}_{s}"] = np.array(self.hashes[(p, s)])
        for k, v in self.extra.pop(name, {}).items():
            arr[k] = np.array(v)
        tmp = self.dir / f".{name}.partial.npz"
        np.savez(tmp, **arr)
        tmp.replace(self.dir / f"{name}.npz")


def yielded(a) -> bool:
    if a.yield_file and Path(a.yield_file).exists():
        say(f"{a.yield_file} exists: stop here (run again with the same --out to go on)")
        return True
    return False


def run_cpu(a, P: dict, names: list[str], store: Store) -> int:
    import multiprocessing

    keys = store.keys
    G["members"] = {}
    for n in names:
        G["members"][n] = build_member(P["members"][P["names"].index(n)], a.role)
    jobs = []
    for n in names:
        meth = P["members"][P["names"].index(n)]["method"]
        todo = list(keys)
        if meth in WARM_METHODS:  # fill the token cache here: a forked worker may not fork again
            for p in POOLS:
                first = next((k for k in todo if k[0] == p), None)
                if first is None:
                    continue
                t = time.time()
                inp, cands = episode(*first)
                s = checked(n, *first, G["members"][n].predict(inp), cands)
                store.put(n, *first, s)
                todo.remove(first)
                say(f"{n} {first[0]} {first[1]} (warm, in the parent): {time.time() - t:.1f} s")
        jobs += [(n, p, s) for p, s in todo]
    say(f"CPU members: {len(names)}, {len(jobs)} jobs, {a.workers} workers")
    t0, errors, secs = time.time(), 0, defaultdict(float)
    with multiprocessing.get_context("fork").Pool(a.workers) as pool:
        for n, p, s, mat, sec, err in pool.imap_unordered(_cpu_job, jobs, chunksize=1):
            if err:
                errors += 1
                say("ERROR", n, p, s, err)
                continue
            secs[n] += sec
            if store.put(n, p, s, mat):
                say(f"{n}: done, {secs[n]:.0f} s of work (total {time.time() - t0:.0f} s)")
    G["members"] = {}
    return errors


def run_tokseq_ens(a, member, name: str, store: Store) -> None:
    """``TokSeqEnsemble.predict``'s arithmetic: each checkpoint's ``TokSeqPlayer.predict``
    z-scored per question and added, checkpoints in the list's order; one checkpoint at a time
    over every split (its game vectors cached across splits)."""
    from aicup_go.player.fusion import zscore_rows
    from aicup_go.player.tokseq import TokSeqPlayer

    ckpts = member.checkpoints[:a.tokseq_max] if a.tokseq_max else member.checkpoints
    acc: dict[tuple[str, str], np.ndarray] = {}
    for i, c in enumerate(ckpts):
        t = time.time()
        m = TokSeqPlayer(c, processes=member.processes, batch=member.batch)
        for p, s in store.keys:
            inp, cands = episode(p, s)
            z = zscore_rows(checked(name, p, s, m.predict(inp), cands))
            acc[(p, s)] = acc[(p, s)] + z if (p, s) in acc else z
        del m
        free_gpu()
        say(f"{name}: checkpoint {i + 1}/{len(ckpts)} {Path(c).parent.name}/{Path(c).name} "
            f"{time.time() - t:.0f} s")
    store.extra[name]["n_checkpoints"] = len(ckpts)
    for (p, s), v in acc.items():
        store.put(name, p, s, v)


def run_tokseq_lr(a, member, name: str, store: Store) -> None:
    """``TokSeqPoolLR.predict`` as it is; its ``features`` (every checkpoint's game vectors side
    by side) called once on all candidate games, then served from that table."""
    from aicup_go.bench.evaluate import EpisodeInput

    t = time.time()
    table: dict = {}
    for p in G["games"]:  # one pool at a time, as the upload's predict calls it
        table.update(member.features(EpisodeInput({p: []}, {p: G["games"][p]})))
        free_gpu()
    say(f"{name}: game vectors of {len(table)} games, {time.time() - t:.0f} s")
    member.features = lambda inp, _t=table: _t  # predict indexes only the games it needs
    for p, s in store.keys:
        t = time.time()
        inp, cands = episode(p, s)
        store.put(name, p, s, checked(name, p, s, member.predict(inp), cands))
        say(f"{name} {p} {s}: {time.time() - t:.1f} s")


def run_level(a, member, name: str, store: Store) -> None:
    """``LevelPoolMember``: ``embed`` once per pool (sorted, as its own predict would), then
    ``predict`` on every split (the cache holds every game; one process from then on, so no
    worker pool is started for nothing)."""
    if a.level_batch:  # tests on a small GPU only: another batch may change the last bits
        member.batch = a.level_batch
    for p in G["games"]:
        t = time.time()
        member.embed([(g.sgf, g.color) for g in G["games"][p]])
        say(f"{name}: {p} games read, {time.time() - t:.0f} s")
    free_gpu()
    member.processes = 1
    for p, s in store.keys:
        t = time.time()
        inp, cands = episode(p, s)
        store.put(name, p, s, checked(name, p, s, member.predict(inp), cands))
        say(f"{name} {p} {s}: {time.time() - t:.1f} s")


def subset(games: list, n: int, seed: int) -> list:
    if not n:
        return games
    cands = sorted({g.player_id for g in games})
    keep = {cands[i] for i in np.random.default_rng(seed).choice(len(cands), n, replace=False)}
    return [g for g in games if g.player_id in keep]


def cmd_logo(a) -> int:
    from aicup_go.bench.layout import candidates_file
    from aicup_go.common.repro import env_snapshot, seed_everything
    from aicup_go.player.hd_member import canon_lookup
    from aicup_go.submit.formats import read_candidates

    seed_everything(0, deterministic=True)
    P = prepare(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    canon = P["run"] / "canon/player"
    games = {p: subset(read_candidates(canon / candidates_file(p)), a.sub, a.sub_seed)
             for p in POOLS if p in a.pools.split(",")}
    splits = (a.only_splits.split(",") if a.only_splits else
              split_names([int(f) for f in a.folds.split(",")], [int(k) for k in a.ks.split(",")],
                          a.nsplits))
    st = setup_pools(games, splits)
    G.update(st)
    keys = [(p, s) for p in games for s in splits]
    names = [P["names"][i] for i in P["keep"]]
    # the whole package (fuse reports the members not computed yet as missing)
    weights = {n: w for n, w in zip(P["names"], P["weights"]) if w != 0 or a.with_zero}
    look = canon_lookup(str(canon / "canon.json"))
    meta = {}
    for p in games:
        cands, by = st["order"][p]
        meta[f"cands_{p}"] = np.array([official_id(c) for c in cands])
        meta[f"games_{p}"] = np.array([[official_id(g.game_id) for g in by[c]] for c in cands])
        meta[f"white_{p}"] = np.array([[g.color == "W" for g in by[c]] for c in cands])
        meta[f"hd_{p}"] = np.array([[look(g.sgf) for g in by[c]] for c in cands], np.int8)
        meta[f"pool_hash_{p}"] = np.array(st["pool hash"][p])
    for (p, s), q in st["q"].items():
        meta[f"q_{p}_{s}"], meta[f"hash_{p}_{s}"] = q, np.array(st["hash"][(p, s)])
    info = {"note": NOTE, "run": str(P["run"]), "start": P["start"], "weights": weights,
            "methods": {n: m["method"] for n, m in zip(P["names"], P["members"])},
            "k": P["k"], "assign": P["assign"], "pools": list(games), "splits": splits,
            "sub": a.sub, "sub seed": a.sub_seed, "tokseq max": a.tokseq_max,
            "split rule": "k1f<f>: each candidate's f-th game (game id order) is a 1-game question; "
                          "k<k>s<s>: np.random.default_rng(1000*k+s), one "
                          "permutation(10) per candidate in sorted candidate order, the first k "
                          "positions are the question; references: the other "
                          "games in the candidates file's order",
            "manifest": P["manifest"], "manifest problems": P["manifest problems"],
            "remapped (tests only)": P["remapped"], "left out":
                [n for i, n in enumerate(P["names"]) if i not in P["keep"]],
            "env": env_snapshot()}
    old = out / "spec.json"
    if old.exists():
        prev = json.loads(old.read_text(encoding="utf-8"))
        if prev["start"] != info["start"] or prev["sub"] != a.sub or prev["weights"] != weights:
            raise SystemExit(f"{out} holds another run's matrices (start.txt, --sub or the "
                             "member set differ)")
        info["splits"] = prev["splits"] + [s for s in splits if s not in prev["splits"]]
        info["pools"] = prev["pools"] + [p for p in games if p not in prev["pools"]]
    (out / "spec.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n",
                                   encoding="utf-8")
    meta_old = out / "meta.npz"
    if meta_old.exists():
        with np.load(meta_old, allow_pickle=False) as z:
            for k, v in meta.items():
                if k in z and k.startswith("hash_") and str(z[k]) != str(v):
                    raise SystemExit(f"{out}: split {k} differs from the saved one")
            meta = {**{k: z[k] for k in z.files}, **meta}
    np.savez(out / "meta.npz", **meta)
    store = Store(out, keys, st["hash"])
    methods = {n: P["members"][P["names"].index(n)]["method"] for n in names}
    n_tok = None
    todo = []
    for n in names:
        nc = None
        if methods[n] == "tokseq-ens":
            m = P["members"][P["names"].index(n)]["params"]["checkpoints"]
            nc = n_tok = min(len(m), a.tokseq_max) if a.tokseq_max else len(m)
        if a.force or not store.done(n, nc):
            todo.append(n)
        else:
            say(f"{n}: already saved, skipped")
    cpu = [n for n in todo if methods[n] not in GPU_METHODS]
    gpu = [n for n in todo if methods[n] in GPU_METHODS]
    t0 = time.time()
    errors = 0
    if cpu and not yielded(a):
        errors += run_cpu(a, P, cpu, store)
    if gpu:
        cap_gpu(a)
    for n in gpu:
        if yielded(a):
            return 3
        t = time.time()
        member = build_member(P["members"][P["names"].index(n)], a.role)
        if methods[n] == "tokseq-ens":
            run_tokseq_ens(a, member, n, store)
        elif methods[n] == "tokseq-lr":
            run_tokseq_lr(a, member, n, store)
        elif methods[n] == "level-lr":
            run_level(a, member, n, store)
        else:
            raise SystemExit(f"{n}: method {methods[n]} has no GPU stage here (weight 0 members "
                             "are left out by default)")
        del member
        free_gpu()
        say(f"{n}: done {time.time() - t:.0f} s (total {time.time() - t0:.0f} s)")
    if errors:
        say(f"{errors} jobs failed: their members are not saved; run again with the same --out")
        return 1
    say(f"members done in {time.time() - t0:.0f} s; tokseq checkpoints {n_tok}")
    return fuse(out, a.dev_pairs)


# ---- fuse ---------------------------------------------------------------------------------------

def load_pkg(pkg: Path) -> tuple[dict, dict, dict]:
    info = json.loads((pkg / "spec.json").read_text(encoding="utf-8"))
    with np.load(pkg / "meta.npz", allow_pickle=False) as z:
        meta = {k: z[k] for k in z.files}
    files = {}
    for n in info["weights"]:
        f = pkg / "scores" / f"{n}.npz"
        if f.exists():
            files[n] = np.load(f, allow_pickle=False)
    return info, meta, files


def mutual(top1: np.ndarray) -> set:
    t = top1.tolist()
    return {(i, j) for i, j in enumerate(t) if i < j and t[j] == i}


def pairs_summary(per_split: dict[str, set]) -> dict:
    from collections import Counter

    cnt = Counter()
    for v in per_split.values():
        cnt.update(v)
    return {"per split": {s: len(v) for s, v in per_split.items()},
            "mean per split": round(float(np.mean([len(v) for v in per_split.values()])), 3),
            "in >= 2 splits (fixed)": int(sum(n >= 2 for n in cnt.values())),
            "in every split": int(sum(n == len(per_split) for n in cnt.values())),
            "in any split": len(cnt),
            "candidates in any pair": len({x for pr in cnt for x in pr})}


def fuse(pkg: Path, dev_pairs: float = 0.83, extra_variants: dict | None = None) -> int:
    """The logo report (``logo.json``) from ``pkg``'s matrices."""
    from aicup_go.player.assign import switch_statistics
    from aicup_go.player.fusion import zscore_rows

    info, meta, files = load_pkg(pkg)
    w_all = info["weights"]
    have = [n for n in w_all if n in files]
    missing = [n for n in w_all if n not in files]
    splits, pools = info["splits"], [p for p in info["pools"] if f"cands_{p}" in meta]
    keys = [(p, s) for p in pools for s in splits
            if all(f"{p}_{s}" in files[n] and str(files[n][f"hash_{p}_{s}"]) == str(meta[f"hash_{p}_{s}"])
                   for n in have)]
    w = {n: w_all[n] for n in have}
    methods = info["methods"]
    heads = [n for n in have if methods.get(n) == "kg-head"]
    g48 = [n for n in heads if n.startswith("g48-")]
    t6 = [n for n in heads if n.startswith("g48t-")]
    variants: dict[str, tuple[dict, bool]] = {"package (s-norm)": (w, True),
                                              "package, no s-norm": (w, False)}
    for n in have:
        variants[f"without {n}"] = ({m: v for m, v in w.items() if m != n}, True)
    for label, grp in (("all K-heads", heads), ("11 g48 heads", g48), ("6 g48t heads", t6)):
        if grp:
            variants[f"without {label}"] = ({m: v for m, v in w.items() if m not in grp}, True)
    if t6:
        variants["T6 (6 g48t heads, equal z-sum, no s-norm)"] = \
            ({n: 1.0 for n in t6}, False)
    for n in have:
        variants[f"alone {n} (no s-norm)"] = ({n: 1.0}, False)
    variants.update(extra_variants or {})
    sc: dict = defaultdict(dict)   # variant -> (pool, split) -> per-question score
    t1: dict = defaultdict(dict)
    pr: dict = defaultdict(dict)   # variant -> (pool, split) -> mutual pairs
    switch = {}
    for p, s in keys:
        z = {n: zscore_rows(files[n][f"{p}_{s}"].astype(np.float64)) for n in have}
        t = np.arange(len(meta[f"cands_{p}"]))
        for v, (wv, sn) in variants.items():
            if not wv:
                continue
            f = fuse_matrix(z, wv, info["k"] if sn else None)
            r = ranks_of(f, t)
            sc[v][(p, s)], t1[v][(p, s)] = task_score(r), (r == 1).astype(float)
            pr[v][(p, s)] = mutual(top1_of(f))
            if v == "package (s-norm)":
                st = switch_statistics(f)
                on = (st["distinct_first"] >= info["assign"].get("min_distinct", 0.97)
                      and st["mutual_best"] >= info["assign"].get("min_mutual", 0.92))
                switch[f"{p} {s}"] = {**{k: round(x, 4) for k, x in st.items()},
                                      "auto would assign": bool(on and info["assign"].get("mode") == "auto")}
    ks = sorted({int(re.match(r"k(\d+)", s)[1]) for s in splits})

    def agg(v: str, p: str, k: int, base: str | None = None) -> dict | None:
        ss = [s for s in splits if s.startswith(f"k{k}") and (p, s) in sc[v]]
        if not ss:
            return None
        a_ = np.stack([sc[v][(p, s)] for s in ss])  # (splits, candidates)
        out = {"score": round(float(a_.mean()), 4),
               "top1": round(float(np.mean([t1[v][(p, s)] for s in ss])), 4),
               "se": round(float(a_.mean(axis=0).std(ddof=1) / np.sqrt(a_.shape[1])), 4),
               "splits": len(ss)}
        if base:
            b = np.stack([sc[base][(p, s)] for s in ss])
            d = (a_ - b).mean(axis=0)
            out["diff"] = round(float(d.mean()), 4)
            out["diff se"] = round(float(d.std(ddof=1) / np.sqrt(len(d))), 4)
        return out

    res: dict = {"note": NOTE, "members (weights)": w, "missing members": missing,
                 "tokseq checkpoints": int(files["tokseq"]["n_checkpoints"])
                 if "tokseq" in files and "n_checkpoints" in files["tokseq"] else None,
                 "splits": splits, "split rule": info["split rule"], "sub": info["sub"],
                 "complete (pool, split)": len(keys), "s-norm k": info["k"],
                 "assign switch (reported, not applied)": switch, "by k": {}}
    for k in ks:
        blk: dict = {}
        for v in variants:
            base = "package (s-norm)" if v.startswith("without") else None
            row = {p: agg(v, p, k, base) for p in pools}
            if any(row.values()):
                blk[v] = row
        pairs = {}
        for v in ("package (s-norm)", "package, no s-norm",
                  "T6 (6 g48t heads, equal z-sum, no s-norm)",
                  *[x for x in variants if x.startswith("alone ")]):
            if v in pr:
                pairs[v] = {p: pairs_summary({s: pr[v][(p, s)] for s in splits
                                             if s.startswith(f"k{k}") and (p, s) in pr[v]})
                            for p in pools if any(s.startswith(f"k{k}") and (p, s) in pr[v]
                                                  for s in splits)}
        n_est = {}
        for p in pools:
            x = pairs.get("package (s-norm)", {}).get(p)
            if x and k == 5:
                n_est[p] = round((x["mean per split"] - dev_pairs) / 0.22, 1)
        blk["mutual pairs"] = pairs
        if n_est:
            blk["mutual pairs: N = (mean per split - dev baseline) / 0.22 (the dev baseline is "
                "--dev-pairs; the package's own dev "
                "baseline is not measured here)"] = {"dev baseline": dev_pairs, **n_est}
        res["by k"][f"k={k}"] = blk
    (pkg / "logo.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n",
                                   encoding="utf-8")
    say(f"logo report: {pkg / 'logo.json'}; members {len(have)}, missing {missing}, "
        f"(pool, split) {len(keys)}")
    for k in ks:
        blk = res["by k"][f"k={k}"]
        for v in ("package (s-norm)", "package, no s-norm"):
            if v in blk:
                say(f"k={k} {v}: " + "  ".join(f"{p} {r['score']:.4f} (top1 {r['top1']:.4f}, "
                                                  f"se {r['se']:.4f})" for p, r in blk[v].items() if r))
        for v, row in blk.items():
            if v.startswith("without"):
                say(f"k={k} {v}: " + "  ".join(f"{p} {r['diff']:+.4f} ({r['diff se']:.4f})"
                                                  for p, r in row.items() if r))
        mp = blk["mutual pairs"].get("package (s-norm)", {})
        say(f"k={k} mutual pairs (package): " + "  ".join(
            f"{p} per split {v['per split']}, fixed {v['in >= 2 splits (fixed)']}" for p, v in mp.items()))
    for f in files.values():
        f.close()
    return 0


# ---- the test set's candidate games -------------------------------------------------------------


def read_test_games(test_dir: Path) -> dict[str, list]:
    """The raw ``candidates2`` files when present (ids ``pub2_...``), else the canon files."""
    from aicup_go.bench.layout import candidates_file
    from aicup_go.submit.formats import read_candidates
    from aicup_go.submit.v2 import set_files

    out = {}
    for p in POOLS:
        raw = set_files(test_dir, p + "2")[1]
        out[p] = read_candidates(raw if raw.exists() else test_dir / candidates_file(p))
    return out


# ---- main ---------------------------------------------------------------------------------------

def main(argv=None) -> int:
    from aicup_go.common.repro import require_hash_seed

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def upload_args(x) -> None:
        x.add_argument("--run", default=RUN, help="the upload run (start.txt, canon/, kg/)")
        x.add_argument("--script", default=SCRIPT, help="the batch whose PARAMS block is run")
        x.add_argument("--manifest", help="default <run>/submissions/player/<version>-added/manifest.json")
        x.add_argument("--no-manifest", action="store_true", help="tests only: no manifest check")
        x.add_argument("--package", default=PACKAGE)
        x.add_argument("--allow-mismatch", action="store_true", help="tests only")
        x.add_argument("--role", default="final", help="'any' skips the checkpoint role check (tests)")
        x.add_argument("--remap", action="append", default=[],
                       help="tests only: OLD=NEW prefix for checkpoints that do not exist")
        x.add_argument("--members", help="only these members (package names)")
        x.add_argument("--skip", help="leave these members out")
        x.add_argument("--with-zero", action="store_true", help="also the weight-0 members")
        x.add_argument("--yield-file", default="runs/YIELD",
                       help="stop before the next member when this file exists ('' = never)")
        x.add_argument("--out", required=True)
        x.add_argument("--gpu-mib", type=int, default=0,
                       help="cap this process's GPU memory (MiB; 0 = no cap)")

    def split_args(x) -> None:
        x.add_argument("--pools", default="pub,priv")
        x.add_argument("--folds", default="0,1,2,3,4,5,6,7,8,9")
        x.add_argument("--ks", default="1,2,3,5")
        x.add_argument("--nsplits", type=int, default=3)
        x.add_argument("--only-splits", help="comma-separated split names (k1f0, k5s2, ...)")
        x.add_argument("--sub", type=int, default=0, help="tests only: candidates kept per pool")
        x.add_argument("--sub-seed", type=int, default=0)
        x.add_argument("--workers", type=int, default=8)

    r = sub.add_parser("recheck")
    upload_args(r)
    r.add_argument("--upload", help="default <run>/submissions/player/<version>-added/...csv")
    va = sub.add_parser("variant")
    upload_args(va)
    va.add_argument("--recheck", required=True, help="recheck's folder (recheck_scores.npz)")
    va.add_argument("--config", action="append", required=True, help="a variant's JSON config")
    va.add_argument("--features", help="kg_head cache file with the extra heads")
    va.add_argument("--heads-list", default="configs/khead_rounds/official_extra_v1.txt",
                    help="name=checkpoint lines of the features file's heads")
    va.add_argument("--v2-dir", default="data/raw/test/20261108/player",
                    help="the unzipped v2 folder (submit.v2 combine reads it)")
    va.add_argument("--original", default="submissions/player/v0.5.1/player_v0.5.1.csv",
                    help="the upload whose original-set rows are kept (run_player_v2.sh's)")
    va.add_argument("--compare", default="",
                    help="the 1,600-row file each variant is compared with ('' = none)")
    va.add_argument("--compare-added", help="an -added file to compare bytes with (default: "
                    "<run>/submissions/player/<version>-added/player_<version>-added.csv)")
    lg = sub.add_parser("logo")
    upload_args(lg)
    split_args(lg)
    lg.add_argument("--tokseq-max", type=int, default=0, help="tests only: first N checkpoints")
    lg.add_argument("--force", action="store_true", help="recompute saved members")
    lg.add_argument("--level-batch", type=int, default=0,
                    help="tests only: level-lr's network batch (0 = the upload's, 2048)")
    lg.add_argument("--dev-pairs", type=float, default=0.83)
    a = ap.parse_args(argv)
    require_hash_seed()
    for key in ("out", "run", "upload", "manifest", "pkg", "test_dir", "moves", "cache", "recheck",
                "features", "v2_dir", "original", "compare", "compare_added"):
        if getattr(a, key, None):
            setattr(a, key, str(Path(getattr(a, key)).absolute()))
    os.chdir(ROOT)  # the PARAMS block and the members read repo-relative paths
    if getattr(a, "yield_file", None) == "":
        a.yield_file = None
    if getattr(a, "config", None):
        a.config = [str(Path(c).absolute()) for c in a.config]
    return {"recheck": cmd_recheck, "variant": cmd_variant, "logo": cmd_logo}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
