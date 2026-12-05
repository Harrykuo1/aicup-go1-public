"""17 個比對頭的盤向量（``load_pool``），供偽標籤程式 ``qpl_labels.py`` 使用；沒有子指令。

``load_pool``：上傳批次快取裡 17 個比對頭（g48 11 個＋g48t 6 個）在官方候選與新題每一盤的盤向量，各頭在該池 7,100 盤上
逐維標準化、單位化後接起來（2,432 維；兩盤的 cos＝17 頭 cos 的平均）。
"""

import csv
import hashlib
import math
from pathlib import Path

import numpy as np

ROOT = str(Path(__file__).resolve().parents[1] / "runs/server4") + "/"  # 上傳批次與留一盤檔所在的資料夾
P = ROOT + "20261120-094830_a0259/logo/"
KC = ROOT + "20261119-162637_player-v2/kg/features.npz"
CANON = ROOT + "20261119-162637_player-v2/canon/player/"


def load_pool(pool: str):
    """(600, 10, D) 候選盤向量與 (n_q, D) 新題題目盤向量；17 頭各自在該池 7,100 盤上逐維標準化、單位化、接起來。"""
    csv.field_size_limit(10**9)
    tag = {"pub": "public", "priv": "private"}[pool]
    with np.load(P + "meta.npz", allow_pickle=False) as z:
        games = z[f"games_{pool}"]
    rows = {}
    with open(CANON + f"player_identification_candidates_{tag}.csv", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows[r["game_id"]] = hashlib.sha256(r["sgf_content"].encode()).hexdigest() + ":" + r["color"]
    qkeys, qg = [], []
    with open(CANON + f"player_identification_test_{tag}.csv", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if "_v2-" not in r["question_id"]:
                continue
            for i in range(1, int(r["num_games"]) + 1):
                qkeys.append(hashlib.sha256(r[f"sgf_{i}"].encode()).hexdigest() + ":" + r[f"color_{i}"])
                qg.append(len(set(qg)) if not qg or i == 1 else qg[-1])
    QGROUP[pool] = np.asarray(qg)  # 每個題目盤屬於第幾題（題目檔給的分組）
    with np.load(KC, allow_pickle=False) as z:
        keys = {str(k): i for i, k in enumerate(z["keys"])}
        idx = np.zeros(games.shape, dtype=np.int64)
        for i, row in enumerate(games):
            for j, g in enumerate(row):
                p_, _, num = str(g).split("_")
                idx[i, j] = keys[rows[f"{p_[:-1]}_g_v2-{num}"]]
        qidx = np.array([keys[k] for k in qkeys if k in keys], dtype=np.int64)
        parts_c, parts_q = [], []
        for h in range(17):
            H = z[f"head_{h}"]
            both = np.concatenate([H[idx.reshape(-1)], H[qidx]])
            both = (both - both.mean(0)) / (both.std(0) + 1e-6)
            both /= np.linalg.norm(both, axis=1, keepdims=True)
            parts_c.append(both[:idx.size])
            parts_q.append(both[idx.size:])
        if INPUT == "x":  # 原始 KataGo 盤平均特徵（kg_head 的 avg 頭讀的東西），在該池 7,100 盤上逐維標準化
            X = z["x"]
            both = np.concatenate([X[idx.reshape(-1)], X[qidx]])
            both = (both - both.mean(0)) / (both.std(0) + 1e-6)
            return (both[:idx.size].reshape(600, 10, -1).astype(np.float32), both[idx.size:].astype(np.float32),
                    len(qkeys))
    c = np.concatenate(parts_c, 1) / math.sqrt(17)
    q = np.concatenate(parts_q, 1) / math.sqrt(17)
    return c.reshape(600, 10, -1).astype(np.float32), q.astype(np.float32), len(qkeys)


INPUT = "heads"
QGROUP = {}
