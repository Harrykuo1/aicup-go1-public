"""KataGo's human model (Human SL, ``b18c384nbt-humanv0``) in PyTorch.

KataGo's own Python code (v1.18.2) loads a plain-dict copy of the raw checkpoint; the rank
settings are rebuilt as KataGo's C++ ``makeBasicRankProfile`` does. ``game_positions`` gives the
network inputs before a game's moves; ``HumanNet`` is the frozen network, with the metadata bias
given directly (a rank setting's or a learned vector), and ``logp`` gives log P(move played).
"""

from __future__ import annotations

import collections
import datetime
import os
import sys
from pathlib import Path

import numpy as np

from aicup_go.common.moves import PASS, game_points
from aicup_go.common.runs import sha256_file

KATAGO_PY = Path("data/external/katago/KataGo-src/python")
SOURCE_CKPT = Path("data/external/katago/b18c384nbt-humanv0.ckpt")
SOURCE_SHA256 = "84b23476b56a73a775a0f09bad7d1c5c435690adb343aa851e80bf198c0c8b27"
CKPT = Path("data/external/katago/b18c384nbt-humanv0.dicts.ckpt")
POS = 19
N_BIN = 22  # binary input planes (model version 14)
N_POLICY = POS * POS + 1  # the points, then pass
MAX_MOVES = 150  # as the Human SL caches
PROFILES = ("rank_15k", "rank_10k", "rank_6k", "rank_3k", "rank_1k", "rank_2d", "rank_4d",
            "rank_7d")


def ensure_assets() -> None:
    """Download whatever is missing (hash-checked; ``katago.assets``): the raw checkpoint and
    KataGo's Python code. Call once in the main process before using the network."""
    from aicup_go.katago.assets import HUMAN_CKPT, fetch, install_katago_python
    if not CKPT.exists():
        fetch(HUMAN_CKPT)
    install_katago_python()
    dict_checkpoint()


def katago_path() -> None:
    """Make KataGo's Python package importable (``import katago``)."""
    p = str(KATAGO_PY.resolve())
    if p not in sys.path:
        sys.path.insert(0, p)


def dict_checkpoint() -> Path:
    """The checkpoint with its training metrics as plain dicts, made once from the pinned
    file (as KataGo's ``migrate_defaultdict_to_dict.py``, without touching the original), so it
    loads with PyTorch's safe loader."""
    if CKPT.exists():
        return CKPT
    import torch
    if sha256_file(SOURCE_CKPT) != SOURCE_SHA256:
        raise SystemExit(f"{SOURCE_CKPT} is not the pinned file (SHA-256 differs)")
    data = torch.load(SOURCE_CKPT, map_location="cpu", weights_only=False)

    def plain(d):
        return {k: dict(v) if isinstance(v, collections.defaultdict)
                else plain(v) if isinstance(v, dict) else v for k, v in d.items()}

    for k in ("running_metrics", "last_val_metrics"):
        if k in data:
            data[k] = plain(data[k])
    tmp = CKPT.with_suffix(".part")
    torch.save(data, tmp)
    tmp.rename(CKPT)
    return CKPT


def inverse_rank(r: str) -> int:
    """KataGo's inverse rank: 9d -> 1, 1d -> 9, 1k -> 10, 15k -> 24."""
    return 10 - int(r[:-1]) if r.endswith("d") else 9 + int(r[:-1])


def profile_row(profile: str) -> np.ndarray:
    """The 192 metadata inputs of ``rank_<r>`` (C++ ``makeBasicRankProfile``: KGS, byo-yomi
    1200 s + 5 x 30 s, ratedness unknown, 2020-03-01). Both sides have the rank, so the row does
    not depend on who moves. The Python dataclass defaults ``tcIsUnknown`` to True, C++ to False."""
    katago_path()
    from katago.game.board import Board
    from katago.game.sgfmetadata import SGFMetadata
    inv = inverse_rank(profile.split("_")[1])
    meta = SGFMetadata(inverseBRank=inv, inverseWRank=inv, bIsHuman=True, wIsHuman=True,
                       gameRatednessIsUnknown=True, tcIsUnknown=False, tcIsByoYomi=True,
                       mainTimeSeconds=1200.0, periodTimeSeconds=30.0, byoYomiPeriods=5,
                       gameDate=datetime.date(2020, 3, 1), source=SGFMetadata.SOURCE_KGS)
    return meta.get_metadata_row(nextPlayer=Board.BLACK, boardArea=POS * POS)


def game_positions(sgf: str, colour: str, config: dict, max_moves: int = MAX_MOVES
                   ) -> dict[str, np.ndarray] | None:
    """The positions before the first ``max_moves`` moves: ``bins`` (packed bits of the binary
    input planes), ``glob`` (global inputs), ``target`` (policy index of the move played) and
    ``own`` (the player's move). None if KataGo's board rejects a move."""
    katago_path()
    from katago.game.board import Board, IllegalMoveError
    from katago.game.features import Features
    from katago.game.gamestate import GameState
    feats = Features(config, POS)
    colors, points = game_points(sgf)
    m = min(len(points), max_moves)
    me = 1 if colour == "W" else 0
    gs = GameState(POS, GameState.RULES_JAPANESE)
    bins, globs = [], []
    for t in range(m):
        b, g = gs.get_input_features(feats)
        bins.append(np.packbits(b[0].astype(bool).reshape(-1)))
        globs.append(g[0].astype(np.float32))
        pt = int(points[t])
        loc = Board.PASS_LOC if pt == PASS else gs.board.loc(pt % POS, pt // POS)
        try:
            gs.play(Board.WHITE if colors[t] else Board.BLACK, loc)
        except IllegalMoveError:
            return None
    target = np.where(points[:m] == PASS, POS * POS, points[:m]).astype(np.int16)
    return {"bins": np.stack(bins) if bins else np.zeros((0, 0), np.uint8),
            "glob": np.stack(globs) if globs else np.zeros((0, 0), np.float32),
            "target": target, "own": colors[:m] == me}


class HumanNet:
    """The frozen Human SL network with the metadata bias given directly."""

    def __init__(self, device: str = "cuda", deterministic: bool = True, tf32: bool = True
                 ) -> None:
        """``deterministic``: the same results on the same machine; ``tf32``: TensorFloat-32
        matmuls and convolutions (faster, still deterministic; PyTorch's default
        for convolutions)."""
        import torch
        katago_path()
        from katago.train.load_model import load_model
        if deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        model, _, _ = load_model(str(dict_checkpoint()), use_swa=False, device=device,
                                 pos_len=POS, verbose=False)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.encoder = model.metadata_encoder

        class Given(torch.nn.Module):
            def forward(self, x, extra_outputs):
                return x

        model.metadata_encoder = Given()
        self.model, self.device, self.config = model, torch.device(device), model.config

    def profile_bias(self, profiles=PROFILES):
        """``(settings, 384)`` biases of the rank settings (the encoder's outputs)."""
        import torch
        rows = torch.tensor(np.stack([profile_row(p) for p in profiles]), device=self.device)
        with torch.no_grad():
            return self.encoder(rows, None)

    def inputs(self, bins: np.ndarray, glob: np.ndarray):
        """Packed planes and globals -> network input tensors."""
        import torch
        n = len(bins)
        planes = np.unpackbits(bins, axis=1)[:, :N_BIN * POS * POS].reshape(n, N_BIN, POS, POS)
        return (torch.from_numpy(planes.astype(np.float32)).to(self.device),
                torch.from_numpy(np.ascontiguousarray(glob, dtype=np.float32)).to(self.device))

    def logp_tensor(self, x_bin, x_glob, target, bias):
        """log P(target) per position (differentiable in ``bias``), occupied points masked (ko and
        suicide points stay in)."""
        import torch
        logits = self.model(x_bin, x_glob, input_meta=bias)[0][0][:, 0, :].float()
        occupied = (x_bin[:, 1] + x_bin[:, 2]).reshape(len(x_bin), -1) > 0
        logits = torch.cat([logits[:, :POS * POS].masked_fill(occupied, float("-inf")),
                            logits[:, POS * POS:]], dim=1)
        return torch.log_softmax(logits, dim=1).gather(1, target[:, None])[:, 0]

    def logp(self, bins: np.ndarray, glob: np.ndarray, target: np.ndarray, bias,
             batch: int = 256) -> np.ndarray:
        """``(positions,)`` log P(move played) under ``bias``: one 384-vector for every position,
        or ``(positions, 384)``."""
        import torch
        bias = torch.as_tensor(bias, dtype=torch.float32, device=self.device)
        out = []
        with torch.no_grad():
            for i in range(0, len(bins), batch):
                xb, xg = self.inputs(bins[i:i + batch], glob[i:i + batch])
                bb = bias[i:i + batch] if bias.dim() == 2 else bias.expand(len(xb), -1)
                t = torch.from_numpy(target[i:i + batch].astype(np.int64)).to(self.device)
                out.append(self.logp_tensor(xb, xg, t, bb).double().cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)
