"""The fusion base (the upload's fusion without the e25 heads) on the official leave-games-out splits.

``parts`` yields, per pool and split, the aligned base (package-13 members, tilt, the opponent-style similarity
member on public, the small-member bundle at s 0.5) and the given extra matrices (``arms``: name -> npz path, row
z-scores); ``one_game_only`` keeps the 1-game splits. ``gated_combo profile`` builds the candidate profiles on it.
"""

from contextlib import ExitStack
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

import A0303_position_match as position
import A0311_player_bundle as bundle

from aicup_go.player.fusion import zscore_rows


def zread(file, key, meta, require_order=False):
    p = key.split("_")[0]
    if str(file[f"hash_{key}"]) != str(meta[f"hash_{key}"]):
        raise ValueError(f"Split hash mismatch: {key}")
    if require_order and not np.array_equal(file[f"cands_{p}"], meta[f"cands_{p}"]):
        raise ValueError(f"Candidate order mismatch: {key}")
    arr = np.asarray(file[key], np.float64)
    n = len(meta[f"cands_{p}"])
    if arr.shape != (n, n) or not np.isfinite(arr).all():
        raise ValueError(f"Invalid matrix: {key}")
    return zscore_rows(arr)


def parts(arms, one_game_only=False):
    """Yield aligned members and upload proxies; every row uses one reference split."""
    with ExitStack() as stack:
        meta = stack.enter_context(np.load(ROOT / bundle.PKG / "meta.npz", allow_pickle=False))
        members = bundle.load_members(bundle.MEMBERS, check_sha=True)
        for per_pool in members.values():
            for entry in per_pool.values():
                stack.enter_context(entry)
        opp = stack.enter_context(np.load(ROOT / bundle.E46["pub"][0], allow_pickle=False))
        files = {a: stack.enter_context(np.load(path, allow_pickle=False)) for a, path in arms.items()}
        for part in position.base_parts(bundle.PKG, bundle.TILT, bundle.TEST_DIR):
            p, split = part["pool"], part["split"]
            if one_game_only and not split.startswith("k1"):
                continue
            key = f"{p}_{split}"
            f = bundle.base_sum(part, bundle.TILT_WEIGHT)
            if p == "pub":
                f += bundle.E46[p][1] * zread(opp, key, meta)
            bases = {"all": f}
            for member in bundle.MEMBERS:
                name = member["name"]
                mat = 0.5 * member["r"] * zread(members[name][p], key, meta)
                for base in bases.values():
                    base += mat

            vectors = {a: zread(z, key, meta, require_order=True) for a, z in files.items()}
            yield p, split, part, bases, vectors
