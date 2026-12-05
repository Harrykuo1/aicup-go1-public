"""比對頭盤向量的共用函式（對手下法相似度成員 ``player_opp_identity`` 用）；沒有子指令。

盤向量：每手 768 維特徵餵給比對頭，每盤每一方一個單位向量。``KHeads``、``HEADS``（用到的 6 個 g48 頭，
SHA-256 登記在 ``KHEAD_TABLE``）、``side_label``、``save_npz`` 等由對手下法相似度成員匯入。
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))


# 讀棋的 worker（forkserver）會把本檔當 __mp_main__ 再匯入一次，它們只跑 `kg_lr.own_positions`：不載 torch、tilt
# 這些重模組（每個 worker 約 1.3 GB，8 個 worker 就超過 10 GB）。
if __name__ != "__mp_main__":
    import torch


FLIP = {"B": "W", "W": "B"}  # 同 style_tilt_official 的 FLIP
WIDTH = 384
# 用到的 6 個 g48 頭：本地考卷上單獨分數最高的 6 個（都是 128 維）
HEADS = ("g48-k6pm6", "g48-k4p", "g48-k6p4", "g48-k6s3", "g48-k4m", "g48-k3b")
KHEAD_DIR = "runs/khead"
# 頭存檔的 manifest（11 個 g48 頭 × 兩個角色）：(角色, 頭) → (存檔名, 訓練 run, SHA-256)
KHEAD_TABLE = {
    ("ma", "g48-k2"): ("step5000.pth", "20261117-113433_player_g48-k2-move-M_A-s0",
                       "692140a3dd3fae84bbe953d97fa27f6fb82f2ea9747437f5e4a357303a21d371"),
    ("ma", "g48-k3b"): ("step8000.pth", "20261117-115528_player_g48-k3b-move-M_A-s0",
                        "1a300648005bdbda304095984020b59e2b4962b5ff0a8c50ea91449e40424b6e"),
    ("ma", "g48-k3c"): ("step8000.pth", "20261117-122111_player_g48-k3c-move-M_A-s0",
                        "b2aeb46a842a59edebfa061e611d692e944e45845462caec28656a5f81960a8e"),
    ("ma", "g48-k4p"): ("step4000.pth", "20261117-124443_player_g48-k4p-move-M_A-s0",
                        "2bd987c596d05cc9a0b70b8512a57e80b28fc61f2f654fa2a33c7c7963279e44"),
    ("ma", "g48-k4m"): ("step8000.pth", "20261117-133017_player_g48-k4m-move-M_A-s0",
                        "74464bbd18a9c7a16b61212d64bdc244756b87eb19b048998eb419f8455c95a6"),
    ("ma", "g48-k4s1"): ("step10000.pth", "20261117-135352_player_g48-k4s1-move-M_A-s1",
                         "aa63d9736c547797f99d0f5c5deb26a17637736c9540d2b567b9f9de13aa3c60"),
    ("ma", "g48-k4s2"): ("step10000.pth", "20261117-141857_player_g48-k4s2-move-M_A-s2",
                         "2ccc2183a8be81bc00582bf7a54d279e6f882ec993a98547e7caf274ec57d6cf"),
    ("ma", "g48-k6s3"): ("step8000.pth", "20261117-144407_player_g48-k6s3-move-M_A-s3",
                         "b386ab310b87740971e8a747849a45cf332ab194feff7bf8c38db9a9c7753024"),
    ("ma", "g48-k6p4"): ("step6000.pth", "20261117-150827_player_g48-k6p4-move-M_A-s4",
                         "5b96e69b152f71dce31659fceba1f2b629f61153aff98d3b0e9a3a231f72a373"),
    ("ma", "g48-k6d5"): ("step10000.pth", "20261117-155240_player_g48-k6d5-move-M_A-s5",
                         "2d60dc9f88ad24c7cb2fb2e467f02bb96506785b1b48cd588b6647c576c13615"),
    ("ma", "g48-k6pm6"): ("step4000.pth", "20261117-161626_player_g48-k6pm6-move-M_A-s6",
                          "44720a2d395a8df4adfe25adf22ac954b8e7cc4073a227798eff5868260761f1"),
    ("final", "g48-k2"): ("step5000.pth", "20261118-033903_player_g48-k2-final-move-final-s0",
                          "e72769891dc746b4d006df98795aeca24435b8e64493b1a29a76b808ba13a745"),
    ("final", "g48-k3b"): ("step8000.pth", "20261118-035534_player_g48-k3b-final-move-final-s0",
                           "30517704d421dd3e28c68d9563ebd825e511f503933d2b578b19f511d093858a"),
    ("final", "g48-k3c"): ("step8000.pth", "20261118-041928_player_g48-k3c-final-move-final-s0",
                           "e553bda3333dcab4621b793bc0f9f1247ab6b0b760b1dd2b9077f2ae6362b480"),
    ("final", "g48-k4p"): ("step4000.pth", "20261118-044003_player_g48-k4p-final-move-final-s0",
                           "806cbd676a685047e5c4a04a0dde191419096e815cb038a6d58a50e799d6318c"),
    ("final", "g48-k4m"): ("step8000.pth", "20261118-051758_player_g48-k4m-final-move-final-s0",
                           "c35e856151d22310e9d03dbffe22177f5794f2dae133651eed7019c0ba87f0eb"),
    ("final", "g48-k4s1"): ("step10000.pth", "20261118-053836_player_g48-k4s1-final-move-final-s1",
                            "9935e3e5820efb7b6fd1d8f6de0e222a9fb3ed9eda952a3915170fe37215f487"),
    ("final", "g48-k4s2"): ("step10000.pth", "20261118-055851_player_g48-k4s2-final-move-final-s2",
                            "c1fbb5f276384fa8f1cebdcb1b822bd3c317a961d07723d85557b2897a1884b5"),
    ("final", "g48-k6s3"): ("step8000.pth", "20261118-061928_player_g48-k6s3-final-move-final-s3",
                            "1c1adee590a67fdda507a1e5e5866a7bcfc5efb4d94c980abe32ae929b57d45f"),
    ("final", "g48-k6p4"): ("step6000.pth", "20261118-064033_player_g48-k6p4-final-move-final-s4",
                            "40109a48d0b3ae7fd4acb8a6b706ee9611ee87b972e1da5d95095f9d5f256293"),
    ("final", "g48-k6d5"): ("step10000.pth", "20261118-072028_player_g48-k6d5-final-move-final-s5",
                            "cf620172c6de4d5e1f89f8e3bb1a7f68b72ae50f9b4157cc337bf560fb14f647"),
    ("final", "g48-k6pm6"): ("step4000.pth", "20261118-074908_player_g48-k6pm6-final-move-final-s6",
                             "a67077fd3fb527f00f49a095b7956255adb902cfc50b878396534c909b706b55"),
}
# clean 角色的頭：頭名 → {file, run, sha256}
CLEAN_HEADS = "configs/khead_rounds/clean1121_heads.json"


def numerics() -> None:
    """和讀棋時建 HumanNet 的設定一樣（確定性核心＋TF32；同 ``style_tilt_official.numerics``）。要在任何 CUDA 動作之前呼叫。"""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def own_label(color: str, hd: int) -> str:
    """考生的手在 SGF 標的顏色（讓子棋 HD ≥ 2 時，標記和實際顏色相反）。"""
    if color not in FLIP:
        raise ValueError(f"color {color!r}")
    return color if hd < 2 else FLIP[color]


def side_label(color: str, hd: int, side: str) -> str:
    own = own_label(color, hd)
    if side == "own":
        return own
    if side == "opp":
        return FLIP[own]
    raise ValueError(f"side {side!r}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_npz(path: Path, arrays: dict) -> None:
    """np.savez 會把寫檔時間寫進 zip（重跑的檔案雜湊就不同）；這裡固定時間戳、照給的順序寫，內容相同 → 檔案
    逐位相同。先寫暫存檔再改名（中途被停不會留下半個檔）。np.load 照常讀。"""
    tmp = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for k, v in arrays.items():
            info = zipfile.ZipInfo(f"{k}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            with zf.open(info, "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(v), allow_pickle=False)
    os.replace(tmp, path)


def write_sums(out: Path, names: list[str]) -> None:
    lines = [f"{sha256_file(out / n)}  {n}\n" for n in names]
    (out / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")


def git_commit() -> dict[str, object]:
    def run(*cmd):
        try:
            return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=10,
                                  check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    status = run("git", "status", "--porcelain", "--untracked-files=no")
    return {"commit": run("git", "rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}


def json_dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


# ---- K-head 頭 -------------------------------------------------------------------------------------

def head_path(role: str, head: str, khead_dir: str) -> tuple[Path, str]:
    """(角色, 頭) 的存檔：依序找 --khead-dir 與 runs/ 底下的幾個位置，SHA-256 要和登記的相同。"""
    if role == "clean":
        table = json.loads((ROOT / CLEAN_HEADS).read_text(encoding="utf-8"))
        if head not in table:
            raise SystemExit(f"{CLEAN_HEADS} 沒有 {head}")
        name, run, sha = table[head]["file"], table[head]["run"], table[head]["sha256"]
    elif (role, head) not in KHEAD_TABLE:
        raise SystemExit(f"沒有 {role}/{head} 的登記（KHEAD_TABLE 只有 g48 頭）")
    else:
        name, run, sha = KHEAD_TABLE[(role, head)]
    tries = [Path(khead_dir) / role / head / name, ROOT / "runs" / run / name, ROOT / "runs/server1" / run / name]
    for p in tries:
        p = p if p.is_absolute() else ROOT / p
        if p.exists():
            got = sha256_file(p)
            if got != sha:
                from aicup_go.common.repro import sha_mismatch

                sha_mismatch(f"{p}：SHA-256 {got[:12]}… 不是登記的 {sha[:12]}…")
            return p, sha
    raise SystemExit(f"找不到 {role}/{head} 的存檔，試過：" + "、".join(str(p) for p in tries))


class KHeads:
    """幾個 K-head 頭（同一角色）；``embed`` 一次算一批「盤的一方」的指紋（照 `KHeadMember.embed`：move 頭取
    前 cap 手與手數，avg 頭取 `game_average`；沒有手的一方＝空盤的輸出，同 `KHeadMember._empty`）。"""

    def __init__(self, role: str, names: list[str], khead_dir: str, device) -> None:
        from aicup_go.player.kg_head import build_head

        self.role, self.names, self.device = role, list(names), device
        self.paths, self.sha, self.nets = [], [], []
        dims = set()
        for n in self.names:
            p, sha = head_path(role, n, khead_dir)
            ck = torch.load(p, map_location="cpu", weights_only=False)
            cfg, sd = ck["config"], ck["state_dict"]
            net = build_head(cfg, sd["mu"], sd["sd"])
            net.load_state_dict(sd)
            self.nets.append((cfg, net.eval().to(device)))
            self.paths.append(str(p))
            self.sha.append(sha)
            dims.add(int(cfg["dim"]))
        if len(dims) != 1:
            raise SystemExit(f"頭的維度不同 {sorted(dims)}：請選同維度的頭")
        self.dim = dims.pop()

    def embed(self, items: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        """items：每項 (x (手數, 768), 手數)；回傳 (項數, 頭數, 維度) float32。"""
        from aicup_go.player.kg_head import game_average

        out = np.zeros((len(items), len(self.nets), self.dim), np.float32)
        if not items:
            return out
        with torch.no_grad():
            for h, (cfg, net) in enumerate(self.nets):
                if cfg["head"] == "move":
                    cap = int(cfg["cap"])
                    lens = [min(len(p), cap) for _, p in items]
                    m = max(max(lens), 1)
                    xx = np.zeros((len(items), m, 2 * WIDTH), np.float16)
                    pl = np.zeros((len(items), m), np.int64)
                    mk = np.zeros((len(items), m), bool)
                    for i, ((x, ply), n) in enumerate(zip(items, lens)):
                        xx[i, :n] = x[:n].astype(np.float16)
                        pl[i, :n] = np.asarray(ply[:n], np.int64)
                        mk[i, :n] = True
                    v = net(torch.from_numpy(xx).to(self.device), torch.from_numpy(pl).to(self.device),
                            torch.from_numpy(mk).to(self.device))
                else:
                    a = np.stack([game_average(x, np.asarray(p)) for x, p in items]).astype(np.float32)
                    v = net(torch.from_numpy(a).to(self.device))
                out[:, h] = v.float().cpu().numpy()
        return out

    def describe(self) -> dict:
        return {"role": self.role, "heads": self.names, "paths": self.paths, "sha256": self.sha,
                "dim": self.dim}
