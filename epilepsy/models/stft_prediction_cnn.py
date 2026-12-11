"""Channel-aware STFT-CNN expert adapted for seizure prediction."""

from __future__ import annotations

import torch
from torch import nn

from epilepsy.features import LogSTFT, frequency_bin_mask

from .common import ExpertOutput, apply_channel_mask, make_group_norm, validate_raw


class _SpectralBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            make_group_norm(out_channels),
            nn.GELU(),
        )


class STFTPredictionCNNExpert(nn.Module):
    """Learn channel-specific EEG time-frequency transitions before fusion."""

    def __init__(
        self,
        in_channels: int = 18,
        embedding_dim: int = 64,
        *,
        sample_rate_hz: int = 256,
        base_channels: int = 8,
        n_fft: int = 128,
        hop_length: int = 32,
        low_hz: float = 0.5,
        high_hz: float = 45.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.transform = LogSTFT(n_fft=n_fft, hop_length=hop_length, power=2.0)
        selected = frequency_bin_mask(sample_rate_hz, n_fft, low_hz, high_hz)
        if not selected.any():
            raise ValueError("configured STFT band selects no frequency bins")
        self.register_buffer("frequency_mask", selected, persistent=False)
        channel_features = in_channels * base_channels
        self.channel_encoder = nn.Sequential(
            nn.Conv2d(
                in_channels,
                channel_features,
                kernel_size=3,
                padding=1,
                groups=in_channels,
                bias=False,
            ),
            make_group_norm(channel_features),
            nn.GELU(),
            nn.Conv2d(
                channel_features,
                channel_features,
                kernel_size=3,
                padding=1,
                groups=channel_features,
                bias=False,
            ),
            make_group_norm(channel_features),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(channel_features, base_channels * 2, kernel_size=1, bias=False),
            make_group_norm(base_channels * 2),
            nn.GELU(),
            _SpectralBlock(base_channels * 2, base_channels * 4, stride=2),
            _SpectralBlock(base_channels * 4, base_channels * 4, stride=2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.embedding = nn.Sequential(
            nn.Flatten(),
            nn.Linear(base_channels * 4, embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(embedding_dim, 1)

    def forward(
        self, raw: torch.Tensor, channel_mask: torch.Tensor | None = None
    ) -> ExpertOutput:
        validate_raw(raw, self.in_channels)
        raw = apply_channel_mask(raw, channel_mask)
        spectrogram = self.transform(raw)[:, :, self.frequency_mask, :]
        features = self.fusion(self.channel_encoder(spectrogram))
        embedding = self.embedding(features)
        return ExpertOutput(embedding=embedding, logits=self.classifier(embedding).squeeze(-1))
