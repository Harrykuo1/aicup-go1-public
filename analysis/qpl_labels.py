"""多盤題的偽標籤（題目 → 候選），給偽標籤比對頭訓練用（訓練參數 ``--ext-extra``）。

規則：
  - 盤向量＝17 個比對頭的盤向量，各頭在該池 7,100 盤上逐維標準化、單位化、接起來。
  - 每位候選的中心＝參考盤平均（單位化）。題目向量＝題目各盤平均（單位化）。cos 排名。
  - 只標多盤題（2、3、5 盤）；邊際（第 1 − 第 2 的 cos）在該池多盤題的前 FRAC 才標，標成第 1 名。
  - 參考盤三種：f0（拿掉每位候選的第 0 盤）、f5（拿掉第 5 盤）、all（10 盤都用）。
只報告：每池、每種參考盤標了幾題、幾盤、幾位候選。輸出寫在本檔旁邊：``qpl_labels_f<比例×100>.json``（例如
``qpl_labels_f50.json``）與每種參考盤一份的 ``qpl_labels_f<比例×100>_<f0|f5|all>_extra.json``；比例是命令列第一個參數。
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from pilot_adapter import CANON, QGROUP, load_pool

REPO = Path(__file__).resolve().parents[1]  # repo 根目錄
P = str(REPO / "runs/server4/20261120-094830_a0259/logo") + "/"
FRAC = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3  # 標記比例（命令列第一個參數，預設 0.3；組版用 0.5）


def main():
    csv.field_size_limit(10**9)
    out = {"rule": __doc__.split("規則")[1].split("只報告")[0].strip(), "frac": FRAC, "pools": {}}
    for pool, tag in (("pub", "public"), ("priv", "private")):
        C, Q, _ = load_pool(pool)
        qg = QGROUP[pool]
        with np.load(P + "meta.npz", allow_pickle=False) as z:
            cands = [str(c) for c in z[f"cands_{pool}"]]
        qids = []
        with open(CANON + f"player_identification_test_{tag}.csv", newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if "_v2-" in r["question_id"]:
                    qids.append(r["question_id"].replace("_q_v2-", "2_q_"))  # canon 題號 → 官方題號
        sizes = np.bincount(qg)
        multi = np.flatnonzero(sizes >= 2)
        qv = np.stack([Q[qg == q].mean(0) for q in multi])
        qv /= np.linalg.norm(qv, axis=1, keepdims=True)
        res = {}
        for mode, keep in (("f0", [j for j in range(10) if j != 0]), ("f5", [j for j in range(10) if j != 5]),
                           ("all", list(range(10)))):
            cent = C[:, keep].mean(1)
            cent /= np.linalg.norm(cent, axis=1, keepdims=True)
            s = qv @ cent.T
            o = np.sort(s, axis=1)
            mg = o[:, -1] - o[:, -2]
            sel = mg >= np.quantile(mg, 1 - FRAC)
            top = s.argmax(1)
            qorder = {q_: i for i, q_ in enumerate(sorted(qids))}  # test-extract numbers a pool's questions in sorted id order
            corder = {c_: i for i, c_ in enumerate(sorted(cands))}
            rows = [{"pool": 0 if pool == "pub" else 1, "question_id": qids[q], "question index": qorder[qids[q]],
                     "num_games": int(sizes[q]), "candidate": cands[int(c)], "candidate index": corder[cands[int(c)]],
                     "margin": round(float(m), 5)} for q, c, m, k in zip(multi, top, mg, sel) if k]
            by = {int(n): int(sum(r["num_games"] == n for r in rows)) for n in (2, 3, 5)}
            res[mode] = {"labelled questions": len(rows), "by size": by,
                         "labelled games": int(sum(r["num_games"] for r in rows)),
                         "distinct candidates": len({r["candidate"] for r in rows}),
                         "labels": rows}
            print(pool, mode, {k: v for k, v in res[mode].items() if k != "labels"}, flush=True)
        same = len({(r["question_id"], r["candidate"]) for r in res["f0"]["labels"]}
                   & {(r["question_id"], r["candidate"]) for r in res["f5"]["labels"]})
        res["f0 and f5 same labels"] = same
        out["pools"][pool] = res
    with open(__file__.replace(".py", f"_f{round(FRAC * 100)}.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    for mode in ("f0", "f5", "all"):  # --ext-extra 用的檔：每種參考盤（f0、f5、all）各一份（每列標明池）
        with open(__file__.replace(".py", f"_f{round(FRAC * 100)}_{mode}_extra.json"), "w", encoding="utf-8") as fh:
            json.dump([r for p_ in ("pub", "priv") for r in out["pools"][p_][mode]["labels"]], fh, indent=0)


if __name__ == "__main__":
    main()
