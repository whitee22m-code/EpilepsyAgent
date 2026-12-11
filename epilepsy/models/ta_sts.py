"""Compact triple-attention temporal-spectral-spatial seizure expert."""

from __future__ import annotations

import torch
from torch import nn

from .common import (
    ExpertOutput,
    apply_channel_mask,
    make_group_norm,
    validate_raw,
)


DEFAULT_EEG_BANDS = (
    (0.5, 4.0),
    (4.0, 8.0),
    (8.0, 13.0),
    (13.0, 30.0),
    (30.0, 45.0),
)


class TripleAttention(nn.Module):
    """Gate `[B, F, C, T]` features along feature, channel and time axes."""

    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        hidden = max(1, feature_dim // 4)
        self.feature_gate = nn.Sequential(
            nn.Conv2d(feature_dim, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, feature_dim, kernel_size=1),
            nn.Sigmoid(),
        )
        self.channel_gate = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=(3, 1), padding=(1, 0)), nn.Sigmoid()
        )
        self.time_gate = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=(1, 7), padding=(0, 3)), nn.Sigmoid()
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4:
            raise ValueError(f"triple attention expects [B, F, C, T], got {inputs.shape}")
        feature_weights = self.feature_gate(inputs.mean(dim=(2, 3), keepdim=True))
        channel_weights = self.channel_gate(inputs.mean(dim=(1, 3), keepdim=True))
        time_weights = self.time_gate(inputs.mean(dim=(1, 2), keepdim=True))
        return (
            inputs * feature_weights
            + inputs * channel_weights
            + inputs * time_weights
        ) / 3.0


class TripleAttentionSTExpert(nn.Module):
    """Fuse multi-scale temporal, spectral-band and dynamic graph evidence."""

    def __init__(
        self,
        in_channels: int = 18,
        embedding_dim: int = 64,
        *,
        sample_rate_hz: int = 256,
        feature_dim: int = 24,
        temporal_kernels: tuple[int, ...] = (3, 7, 15),
        bands: tuple[tuple[float, float], ...] = DEFAULT_EEG_BANDS,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if not temporal_kernels or any(
            kernel < 3 or kernel % 2 == 0 for kernel in temporal_kernels
        ):
            raise ValueError("temporal kernels must be non-empty odd integers >= 3")
        nyquist = sample_rate_hz / 2.0
        if not bands or any(not 0.0 <= low < high <= nyquist for low, high in bands):
            raise ValueError("TA-STS bands must be non-empty and lie below Nyquist")
        self.in_channels = int(in_channels)
        self.sample_rate_hz = int(sample_rate_hz)
        self.bands = tuple((float(low), float(high)) for low, high in bands)
        self.decimation = 8
        self.temporal_branches = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(1, feature_dim, kernel, padding=kernel // 2, bias=False),
                make_group_norm(feature_dim),
                nn.GELU(),
            )
            for kernel in temporal_kernels
        )
        self.spectral_projection = nn.Sequential(
            nn.Conv2d(len(bands), feature_dim, kernel_size=1, bias=False),
            make_group_norm(feature_dim),
            nn.GELU(),
        )
        self.attention = TripleAttention(feature_dim)
        self.graph_projection = nn.Sequential(
            nn.Conv2d(feature_dim, feature_dim, kernel_size=1, bias=False),
            make_group_norm(feature_dim),
            nn.GELU(),
        )
        self.embedding = nn.Sequential(
            nn.Linear(feature_dim, embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(embedding_dim, 1)

    def _band_envelopes(self, raw: torch.Tensor, target_length: int) -> torch.Tensor:
        samples = raw.shape[-1]
        spectrum = torch.fft.rfft(raw, dim=-1)
        frequencies = torch.fft.rfftfreq(
            samples, d=1.0 / self.sample_rate_hz, device=raw.device
        )
        masks = torch.stack(
            [(frequencies >= low) & (frequencies < high) for low, high in self.bands]
        )
        filtered = spectrum.unsqueeze(1) * masks[None, :, None, :]
        envelopes = torch.fft.irfft(filtered, n=samples, dim=-1).abs()
        batch, bands, channels, _ = envelopes.shape
        envelopes = nn.functional.adaptive_avg_pool1d(
            envelopes.reshape(batch * bands * channels, 1, samples), target_length
        )
        return envelopes.reshape(batch, bands, channels, target_length)

    def _graph(
        self, decimated: torch.Tensor, channel_mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        centered = decimated - decimated.mean(dim=-1, keepdim=True)
        normalized = centered / centered.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        weights = torch.matmul(normalized, normalized.transpose(1, 2)).abs()
        if channel_mask is None:
            valid = torch.ones(decimated.shape[:2], dtype=torch.bool, device=decimated.device)
        else:
            valid = channel_mask.to(device=decimated.device, dtype=torch.bool)
        valid_edges = valid.unsqueeze(1) & valid.unsqueeze(2)
        weights = weights * valid_edges.to(weights.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return weights, valid

    def forward(
        self, raw: torch.Tensor, channel_mask: torch.Tensor | None = None
    ) -> ExpertOutput:
        validate_raw(raw, self.in_channels)
        raw = apply_channel_mask(raw, channel_mask)
        decimated = nn.functional.avg_pool1d(
            raw, kernel_size=self.decimation, stride=self.decimation
        )
        batch, channels, length = decimated.shape
        channel_series = decimated.reshape(batch * channels, 1, length)
        temporal = torch.stack(
            [branch(channel_series) for branch in self.temporal_branches]
        ).mean(dim=0)
        temporal = temporal.reshape(batch, channels, -1, length).permute(0, 2, 1, 3)
        spectral = self.spectral_projection(self._band_envelopes(raw, length))
        features = self.attention(temporal + spectral)
        graph, valid = self._graph(decimated, channel_mask)
        propagated = torch.einsum("bij,bfjt->bfit", graph, features)
        features = features + self.graph_projection(propagated)
        mask = valid.to(features.dtype).unsqueeze(1).unsqueeze(-1)
        channel_pooled = (features * mask).sum(dim=2) / mask.sum(dim=2).clamp_min(1.0)
        embedding = self.embedding(channel_pooled.mean(dim=-1))
        return ExpertOutput(embedding=embedding, logits=self.classifier(embedding).squeeze(-1))
