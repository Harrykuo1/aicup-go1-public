"""候選輪廓重排（R7）：題目的分數輪廓和入圍候選自己的輪廓越相關，就把那位候選往上調；只動每題的前 10 名。

題目 i 的輪廓＝s-norm 前的分數列（融合＋修正包 A）；候選 c 的輪廓＝c 在官方候選留一盤 1 盤十折那一列的 s-norm 前分數
（正式題用十折平均），一律 float32 精度。相似度＝Pearson 相關，排除題目自己前
``EXCL``＝20 欄與 c 那一欄，在前 ``K``＝10 名內標準化，乘該題前 10 名最後分數的標準差與份量 w 加到前 10 名上，再整段
平移讓新最小值不低於原第 10 名的分數。只有函式，沒有子指令：``gated_combo`` 與 ``typed_exclusion`` 呼叫這裡的函式。
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True  # import 其他分析程式時不留 __pycache__
ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "analysis")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

POOLS = ("pub", "priv")
K = 10  # 只動前 K 名
EXCL = 20  # 排除題目自己前 EXCL 欄


def resolve(path: str | Path) -> Path:
    return Path(path) if Path(path).is_absolute() else ROOT / path


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(resolve(path), "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---- R7 的核心（純函式；測試直接用） ------------------------------------------------------------------------

def as_profile(x: np.ndarray) -> np.ndarray:
    """輪廓的精度：float32 再轉回 float64（輪廓一律用 float32 精度）。"""
    return np.asarray(x, np.float32).astype(np.float64)


def zk(x: np.ndarray) -> np.ndarray:
    """每列在前 K 名內標準化。"""
    m = x.mean(axis=1, keepdims=True)
    s = x.std(axis=1, keepdims=True)
    return (x - m) / np.where(s > 0, s, 1.0)


def top_of(final: np.ndarray, k: int = K) -> np.ndarray:
    return np.argsort(-final, axis=1, kind="stable")[:, :k]


def corr_feats(pre: np.ndarray, top: np.ndarray, prof_rows, excl: int = EXCL) -> np.ndarray:
    """``pre`` (題數, C) 題目輪廓；``top`` (題數, K) 每題前 K 名；``prof_rows(i)`` → (K, C) 這題前 K 名的候選輪廓。
    回傳 (題數, K)：每位入圍者的輪廓相關（排除題目自己 ``pre`` 的前 ``excl`` 欄與 c 那欄），在前 K 名內標準化。"""
    n, k = top.shape
    ex = np.argsort(-pre, axis=1, kind="stable")[:, :excl]
    out = np.zeros((n, k))
    for i in range(n):
        m = np.ones(pre.shape[1], bool)
        m[ex[i]] = False
        P = prof_rows(i)
        for jj, c in enumerate(top[i]):
            mm = m.copy()
            mm[c] = False
            a = pre[i, mm] - pre[i, mm].mean()
            b = P[jj, mm] - P[jj, mm].mean()
            out[i, jj] = (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    return zk(out)


def test_feats(pre: np.ndarray, prof: np.ndarray, top: np.ndarray, excl: int = EXCL) -> np.ndarray:
    """真題：候選輪廓＝``prof`` (C, C)（十折平均，``gated_combo profile`` 存的）。"""
    return corr_feats(pre, top, lambda i: prof[top[i]], excl)


def topk_rerank(fin: np.ndarray, feat: np.ndarray, k: int, w: float) -> np.ndarray:
    """前 k 名加 w × feat，平移讓新最小值不低於第 k 名原分數；前 k 名外不動。"""
    n = fin.shape[0]
    top = np.argsort(-fin, axis=1, kind="stable")[:, :k]
    out = fin.copy()
    rows = np.arange(n)[:, None]
    base_top = fin[rows, top]
    new = base_top + w * feat
    floor = base_top[:, -1:]
    shift = np.maximum(0.0, floor - new.min(axis=1, keepdims=True))
    out[rows, top] = new + shift
    return out


def scaled_feats(final: np.ndarray, F: np.ndarray, top: np.ndarray) -> np.ndarray:
    """F × 該題前 K 名最後分數的標準差。"""
    sd = final[np.arange(len(final))[:, None], top].std(axis=1, keepdims=True)
    return F * sd


def apply_r7(final: np.ndarray, q_pre: np.ndarray, prof: np.ndarray, w: float, k: int = K,
             excl: int = EXCL) -> tuple[np.ndarray, dict]:
    """真題一池：``final`` (題數, C) 上傳版的最後分數；``q_pre`` 輪廓成員組的 s-norm 前分數；``prof`` (C, C) 候選輪廓；
    份量 ``w``。回傳 (新的最後分數, 中間量)。w＝0 時回傳 ``final`` 本身（同一個物件：逐位不變）。"""
    final = np.asarray(final, np.float64)
    top = top_of(final, k)
    F = test_feats(as_profile(q_pre), as_profile(prof), top, excl)
    feat = scaled_feats(final, F, top)
    new = final if w == 0 else topk_rerank(final, feat, k, w)
    return new, {"top": top, "F": F, "feat": feat}


# ---- 候選輪廓檔 ------------------------------------------------------------------------------------------------

def load_profile(path: Path, want_sha: str) -> dict:
    """``r7_profile.npz`` → {池: (輪廓, 官方 ID 清單)}；檔案的 SHA-256 要等於 ``want_sha``（any＝不核對，只給測試）。"""
    got = sha256(path)
    if want_sha != "any" and got != want_sha:
        from aicup_go.common.repro import sha_mismatch

        sha_mismatch(f"{path} 的 SHA-256 是 {got[:12]}…，不是 {want_sha[:12]}…")
    with np.load(path, allow_pickle=False) as z:
        out = {p: (np.asarray(z[f"{p}__profile"], np.float64), [str(c) for c in z[f"{p}__cands"]]) for p in POOLS}
    for p, (P, c) in out.items():
        if P.shape != (len(c), len(c)) or not np.isfinite(P).all() or len(set(c)) != len(c):
            raise SystemExit(f"{path} {p}：輪廓形狀 {P.shape}、候選 {len(c)} 位或數值不對")
    return out


def profile_in_order(P: np.ndarray, pcands: list[str], cands: list[str], to_official) -> np.ndarray:
    """輪廓（列與欄照 ``pcands``）換成這一池的候選順序 ``cands``（``to_official`` 把上傳的 ID 換成官方 ID）。"""
    pos = {c: i for i, c in enumerate(pcands)}
    try:
        idx = [pos[to_official(c)] for c in cands]
    except KeyError as e:
        raise SystemExit(f"候選 {e} 不在輪廓檔裡") from None
    if sorted(idx) != list(range(len(pcands))):
        raise SystemExit("輪廓檔的候選和這一池的候選不是同一組")
    return P[np.ix_(idx, idx)]
