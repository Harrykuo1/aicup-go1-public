"""Networks of the official 2026 tutorial baselines, copied from AILAB-NDHU/AICup-2026-Tutorial
``network.py`` (commit 359e06f; participants may freely use, modify and redistribute it).
Only formatting and comments differ; layer order and names are unchanged so official state
dicts load as they are.
"""

from __future__ import annotations

import torch.nn.functional as F
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out)


class GoRankResNet(nn.Module):
    """(B, 500, 19, 19) -> (B, 10) level logits."""

    def __init__(self, in_channels: int = 500, num_channels: int = 256, num_blocks: int = 20,
                 num_classes: int = 10) -> None:
        super().__init__()
        self.conv_in = nn.Conv2d(in_channels, num_channels, 3, padding=1)
        self.bn_in = nn.BatchNorm2d(num_channels)
        self.layers = nn.Sequential(*[ResidualBlock(num_channels) for _ in range(num_blocks)])
        self.conv_in2 = nn.Conv2d(num_channels, 6, kernel_size=1)
        self.bn_in2 = nn.BatchNorm2d(6)
        self.fc = nn.Linear(6 * 19 * 19, 2 * 19 * 19)
        self.dropout = nn.Dropout(p=0.5)
        self.fc_2 = nn.Linear(2 * 19 * 19, num_classes)

    def forward(self, x):
        out = F.relu(self.bn_in(self.conv_in(x)))
        out = self.layers(out)
        out = F.relu(self.bn_in2(self.conv_in2(out)))
        out = out.view(out.size(0), -1)
        out = F.relu(self.fc(out))
        out = self.dropout(out)
        return self.fc_2(out)


class GoPlayerResNet(nn.Module):
    """(B, 17, 19, 19) -> (B, 256) L2-normalised embedding."""

    def __init__(self, in_channels: int = 17, num_channels: int = 128, num_blocks: int = 16,
                 embed_dim: int = 256) -> None:
        super().__init__()
        self.conv_in = nn.Conv2d(in_channels, num_channels, 3, padding=1)
        self.bn_in = nn.BatchNorm2d(num_channels)
        self.layers = nn.Sequential(*[ResidualBlock(num_channels) for _ in range(num_blocks)])
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.mlp_head = nn.Sequential(
            nn.Linear(num_channels, num_channels // 2),
            nn.ReLU(),
            nn.Linear(num_channels // 2, embed_dim),
        )

    def forward(self, x):
        out = F.relu(self.bn_in(self.conv_in(x)))
        out = self.layers(out)
        out = self.avg_pool(out)
        out = out.view(out.size(0), -1)
        out = self.mlp_head(out)
        return F.normalize(out, p=2, dim=1)
