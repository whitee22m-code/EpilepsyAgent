"""Shared model contracts and small neural-network building blocks."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class ExpertOutput:
    """Common output returned by every heterogeneous expert."""

    embedding: torch.Tensor
    logits: torch.Tensor

    @property
    def probability(self) -> torch.Tensor:
        return torch.sigmoid(self.logits)


def validate_raw(raw: torch.Tensor, in_channels: int) -> None:
    if raw.ndim != 3:
        raise ValueError(f"raw must have shape [B, C, T], got {tuple(raw.shape)}")
    if raw.shape[1] != in_channels:
        raise ValueError(f"expected {in_channels} channels, received {raw.shape[1]}")
    if not raw.is_floating_point():
        raise TypeError("raw EEG must be a floating-point tensor")


def apply_channel_mask(raw: torch.Tensor, channel_mask: torch.Tensor | None) -> torch.Tensor:
    if channel_mask is None:
        return raw
    if channel_mask.ndim != 2 or channel_mask.shape != raw.shape[:2]:
        raise ValueError(
            "channel_mask must have shape [B, C] matching raw; "
            f"got {tuple(channel_mask.shape)} for raw {tuple(raw.shape)}"
        )
    return raw * channel_mask.to(device=raw.device, dtype=raw.dtype).unsqueeze(-1)


def masked_channel_mean(nodes: torch.Tensor, channel_mask: torch.Tensor | None) -> torch.Tensor:
    if channel_mask is None:
        return nodes.mean(dim=1)
    mask = channel_mask.to(device=nodes.device, dtype=nodes.dtype).unsqueeze(-1)
    denominator = mask.sum(dim=1).clamp_min(1.0)
    return (nodes * mask).sum(dim=1) / denominator


def make_group_norm(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    groups = min(max_groups, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)
