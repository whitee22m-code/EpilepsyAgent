"""Lightweight parallel multi-scale CNN for local preictal waveforms."""

from __future__ import annotations

import torch
from torch import nn

from .common import ExpertOutput, apply_channel_mask, make_group_norm, validate_raw


class _ParallelBranch(nn.Sequential):
    def __init__(self, channels: int, kernel_size: int, dilation: int) -> None:
        padding = dilation * (kernel_size // 2)
        super().__init__(
            nn.Conv1d(
                channels,
                channels,
                kernel_size=kernel_size,
                dilation=dilation,
                padding=padding,
                groups=channels,
                bias=False,
            ),
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            make_group_norm(channels),
            nn.GELU(),
        )


class ParallelCNNExpert(nn.Module):
    """Capture local EEG morphology at several temporal receptive fields."""

    def __init__(
        self,
        in_channels: int = 18,
        embedding_dim: int = 64,
        branch_channels: int = 16,
        kernels: tuple[int, ...] = (7, 15, 31, 63),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if not kernels or any(kernel < 3 or kernel % 2 == 0 for kernel in kernels):
            raise ValueError("parallel CNN kernels must be non-empty odd integers >= 3")
        self.in_channels = int(in_channels)
        self.stem = nn.Sequential(
            nn.Conv1d(
                in_channels,
                branch_channels,
                kernel_size=15,
                stride=4,
                padding=7,
                bias=False,
            ),
            make_group_norm(branch_channels),
            nn.GELU(),
        )
        self.branches = nn.ModuleList(
            _ParallelBranch(branch_channels, kernel, index + 1)
            for index, kernel in enumerate(kernels)
        )
        fused_channels = branch_channels * len(kernels)
        self.fusion = nn.Sequential(
            nn.Conv1d(fused_channels, branch_channels * 2, kernel_size=1, bias=False),
            make_group_norm(branch_channels * 2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.embedding = nn.Sequential(
            nn.Flatten(),
            nn.Linear(branch_channels * 2, embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(embedding_dim, 1)

    def forward(
        self, raw: torch.Tensor, channel_mask: torch.Tensor | None = None
    ) -> ExpertOutput:
        validate_raw(raw, self.in_channels)
        features = self.stem(apply_channel_mask(raw, channel_mask))
        features = self.fusion(torch.cat([branch(features) for branch in self.branches], dim=1))
        embedding = self.embedding(features)
        return ExpertOutput(embedding=embedding, logits=self.classifier(embedding).squeeze(-1))
