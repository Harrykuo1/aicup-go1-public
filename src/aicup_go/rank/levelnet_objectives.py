"""Optional training objectives for the level network (``aicup_go.rank.levelnet``); every option
is off by default, and off means the plain training, bit for bit.

``mask_history`` hides the order of the last moves while keeping the board; ``exclusion_loss``
pushes each move's level posterior away from far levels; ``NeighbourMix`` explains a player's
moves by his level and its two neighbours (learned per player); ``span_mask``, ``OrdinalHeads``
and ``discriminative_loss`` are further variants.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from aicup_go.common.windows import HISTORY

MIX_START = -3.0


def mask_history(x: np.ndarray, rng: np.random.Generator, rate: float, span: int) -> np.ndarray:
    """``x``: (n, planes, 19, 19) windows whose first ``2 * HISTORY`` planes are the own and
    opponent history (the level net's and the style network's). A copy with the order of the last
    ``h`` moves hidden for a share ``rate`` of the positions (the current board unchanged)."""
    if rate <= 0:
        return x
    x = x.copy()
    hit = np.flatnonzero(rng.random(len(x)) < rate)
    spans = rng.integers(2, max(span, 2) + 1, len(hit))
    for i, h in zip(hit, spans):
        h = int(min(h, HISTORY))
        for base in (0, HISTORY):  # own stones, then the opponent's
            cur = x[i, base + HISTORY - 1]
            x[i, base + HISTORY - h:base + HISTORY - 1] = cur
    return x


def level_loglik(logits: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """(N, levels) log P(move t | position, level) from (N, levels, 362) logits."""
    logp = F.log_softmax(logits.float(), dim=2)
    return logp.gather(2, t[:, None, None].expand(-1, logp.shape[1], 1))[:, :, 0]


def exclusion_loss(lp: torch.Tensor, lv: torch.Tensor, gap: int = 2) -> torch.Tensor:
    """Mean over moves of the mean over far levels of -log(1 - q(level))."""
    q = torch.softmax(lp, dim=1)
    levels = torch.arange(lp.shape[1], device=lp.device)
    far = ((levels[None, :] - lv[:, None]).abs() >= gap).float()
    term = -torch.log1p(-q.clamp(max=1 - 1e-6)) * far
    return (term.sum(1) / far.sum(1).clamp_min(1)).mean()


class NeighbourMix(nn.Module):
    """Per training player, the log-weights of the level below and above his label: mixture
    weights softmax([d_p, 0, u_p]), starting at ``MIX_START`` (about 91% on the label) and
    pulled back to it with ``mix_l2``. Validation and every reading use the plain label row."""

    def __init__(self, players: int) -> None:
        super().__init__()
        self.w = nn.Embedding(players, 2)
        nn.init.constant_(self.w.weight, MIX_START)

    def nll(self, lp: torch.Tensor, lv: torch.Tensor, pl: torch.Tensor) -> torch.Tensor:
        """Mean over moves of -log sum_j w_pj P(move | level j), j in label-1, label, label+1."""
        n_lv = lp.shape[1]
        du = self.w(pl)  # (N, 2)
        idx = torch.stack([lv - 1, lv, lv + 1], dim=1)
        valid = (idx >= 0) & (idx < n_lv)
        logits = torch.stack([du[:, 0], torch.zeros_like(du[:, 0]), du[:, 1]], dim=1)
        logw = torch.log_softmax(logits.masked_fill(~valid, float("-inf")), dim=1)
        lpj = lp.gather(1, idx.clamp(0, n_lv - 1)).masked_fill(~valid, float("-inf"))
        return -torch.logsumexp(logw + lpj, dim=1).mean()

    def penalty(self, pl: torch.Tensor) -> torch.Tensor:
        return ((self.w(pl) - MIX_START) ** 2).sum(1).mean()


# ---- span masking, ordinal heads, per-game level loss -------------------------------------

def span_mask(x: np.ndarray, plies: np.ndarray, game_of: np.ndarray, n_plies: np.ndarray,
              rng: np.random.Generator, rate: float, lo: float, hi: float) -> np.ndarray:
    """Span masking: per game, with probability ``rate``, one contiguous span of plies covering
    a share ``lo``..``hi`` of the game; for every window whose move falls inside the span, the
    history frames after the span's first ply show the current board. The order of the span's
    moves is hidden; the board, and which stones the span added, are kept. ``plies``: each
    window's ply; ``game_of``: its game (0..G-1); ``n_plies``: plies per game. Games are visited
    in order, so the draws do not depend on the batch's content."""
    if rate <= 0:
        return x
    x = x.copy()
    for g in range(len(n_plies)):
        hit = rng.random() < rate
        length = int(np.rint(rng.uniform(lo, hi) * n_plies[g]))
        start = int(rng.integers(0, max(int(n_plies[g]) - length, 0) + 1))
        if not hit:
            continue
        for i in np.flatnonzero(game_of == g):
            t = int(plies[i])
            n_hide = min(t - start - 1, HISTORY - 1)
            if start <= t < start + length and n_hide >= 1:
                for base in (0, HISTORY):
                    cur = x[i, base + HISTORY - 1]
                    x[i, base + HISTORY - 1 - n_hide:base + HISTORY - 1] = cur
    return x


class OrdinalHeads(nn.Module):
    """The per-level move heads on one strength axis. Level L's head (the 1 x 1 point
    convolution and the pass row) is A + s_L B + R_L with s_L increasing (cumulative softplus)
    and R_L pulled to 0 (``penalty``); ``plain`` gives the equivalent free heads, so a trained
    network is saved as an ordinary LevelNet."""

    def __init__(self, channels: int, levels: int) -> None:
        super().__init__()
        self.levels = levels
        self.a = nn.Parameter(torch.randn(2, channels + 1) * 0.01)  # point, pass (+ bias)
        self.b = nn.Parameter(torch.randn(2, channels + 1) * 0.01)
        self.r = nn.Parameter(torch.zeros(2, levels, channels + 1))
        self.gap = nn.Parameter(torch.zeros(levels - 1))

    def weights(self) -> torch.Tensor:
        """``(2, levels, channels + 1)``: rows of the point and the pass heads."""
        s = torch.cat([self.gap.new_zeros(1), torch.cumsum(F.softplus(self.gap), 0)])
        return self.a[:, None, :] + s[None, :, None] * self.b[:, None, :] + self.r

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        w = self.weights()
        point = torch.einsum("nchw,lc->nlhw", h, w[0, :, :-1]) + w[0, :, -1][None, :, None, None]
        passes = h.mean(dim=(2, 3)) @ w[1, :, :-1].T + w[1, :, -1]
        return torch.cat([point.flatten(2), passes[:, :, None]], dim=2)

    def penalty(self) -> torch.Tensor:
        return (self.r ** 2).sum() / self.levels

    @torch.no_grad()
    def plain(self, point: nn.Conv2d, passes: nn.Linear) -> None:
        """Write the equivalent free heads into ``point`` and ``passes``."""
        w = self.weights()
        point.weight.copy_(w[0, :, :-1][:, :, None, None])
        point.bias.copy_(w[0, :, -1])
        passes.weight.copy_(w[1, :, :-1])
        passes.bias.copy_(w[1, :, -1])


def discriminative_loss(lp: torch.Tensor, lv: torch.Tensor, moves: int, scale: torch.Tensor,
                        smooth: float = 0.1, adjacent: bool = False) -> torch.Tensor:
    """Per-game level cross-entropy (MMI-style): per game (``moves`` consecutive rows of the
    batch), the level posterior from the summed move log-likelihoods times ``scale``;
    cross-entropy against the label with ``smooth`` moved to its neighbours. ``adjacent``: only
    the label and its two neighbours compete."""
    n_lv = lp.shape[1]
    g = lp.view(-1, moves, n_lv).sum(1) * scale
    y = lv.view(-1, moves)[:, 0]
    levels = torch.arange(n_lv, device=lp.device)
    dist = (levels[None, :] - y[:, None]).abs()
    if adjacent:
        g = g.masked_fill(dist > 1, float("-inf"))
    near = (dist == 1).float()
    target = (dist == 0).float() * (1 - smooth) + near * smooth / near.sum(1, keepdim=True)
    logp = torch.log_softmax(g, dim=1).masked_fill(torch.isinf(g), 0.0)
    return -(target * logp).sum(1).mean()
