"""Functional-connectivity expert for interpretable preictal network changes."""

from __future__ import annotations

import torch
from torch import nn

from epilepsy.features import frequency_bin_mask

from .common import ExpertOutput, apply_channel_mask, validate_raw


DEFAULT_CONNECTIVITY_BANDS = (
    (0.5, 4.0),
    (4.0, 8.0),
    (8.0, 13.0),
    (13.0, 30.0),
    (30.0, 45.0),
)


class FunctionalConnectivityExpert(nn.Module):
    """Classify broadband correlation and band-coherence brain networks."""

    def __init__(
        self,
        in_channels: int = 18,
        embedding_dim: int = 64,
        *,
        sample_rate_hz: int = 256,
        n_fft: int = 256,
        bands: tuple[tuple[float, float], ...] = DEFAULT_CONNECTIVITY_BANDS,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if in_channels < 2:
            raise ValueError("functional connectivity requires at least two channels")
        if not bands:
            raise ValueError("connectivity bands must not be empty")
        self.in_channels = int(in_channels)
        self.n_fft = int(n_fft)
        indices = torch.triu_indices(in_channels, in_channels, offset=1)
        self.register_buffer("edge_rows", indices[0], persistent=False)
        self.register_buffer("edge_cols", indices[1], persistent=False)
        band_masks = [
            frequency_bin_mask(sample_rate_hz, n_fft, float(low), float(high))
            for low, high in bands
        ]
        if any(not mask.any() for mask in band_masks):
            raise ValueError("each connectivity band must select at least one FFT bin")
        self.register_buffer("band_masks", torch.stack(band_masks), persistent=False)
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        edges = in_channels * (in_channels - 1) // 2
        feature_dim = edges * (1 + len(bands))
        self.network = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(embedding_dim, 1)

    def _edge_mask(
        self, raw: torch.Tensor, channel_mask: torch.Tensor | None
    ) -> torch.Tensor:
        if channel_mask is None:
            valid = torch.ones(raw.shape[:2], device=raw.device, dtype=torch.bool)
        else:
            valid = channel_mask.to(device=raw.device, dtype=torch.bool)
        return valid[:, self.edge_rows] & valid[:, self.edge_cols]

    def connectivity_features(
        self, raw: torch.Tensor, channel_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        validate_raw(raw, self.in_channels)
        raw = apply_channel_mask(raw, channel_mask)
        edge_mask = self._edge_mask(raw, channel_mask).to(raw.dtype)

        centered = raw - raw.mean(dim=-1, keepdim=True)
        normalized = centered / centered.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        correlation = torch.matmul(normalized, normalized.transpose(1, 2)).clamp(-1.0, 1.0)
        features = [correlation[:, self.edge_rows, self.edge_cols] * edge_mask]

        if raw.shape[-1] < self.n_fft:
            raw = nn.functional.pad(raw, (0, self.n_fft - raw.shape[-1]))
        batch, channels, samples = raw.shape
        spectrum = torch.stft(
            raw.reshape(batch * channels, samples),
            n_fft=self.n_fft,
            hop_length=max(1, self.n_fft // 2),
            window=self.window.to(device=raw.device, dtype=raw.dtype),
            center=False,
            return_complex=True,
        ).reshape(batch, channels, self.n_fft // 2 + 1, -1)
        eps = torch.finfo(raw.dtype).eps
        for band_mask in self.band_masks:
            band = spectrum[:, :, band_mask, :].flatten(start_dim=2)
            cross = torch.matmul(band, band.conj().transpose(1, 2)).abs()
            power = band.abs().square().sum(dim=-1)
            denominator = torch.sqrt(power.unsqueeze(2) * power.unsqueeze(1)).clamp_min(eps)
            coherence = (cross / denominator).clamp(0.0, 1.0)
            features.append(coherence[:, self.edge_rows, self.edge_cols] * edge_mask)
        return torch.cat(features, dim=1)

    def forward(
        self, raw: torch.Tensor, channel_mask: torch.Tensor | None = None
    ) -> ExpertOutput:
        embedding = self.network(self.connectivity_features(raw, channel_mask))
        return ExpertOutput(embedding=embedding, logits=self.classifier(embedding).squeeze(-1))
