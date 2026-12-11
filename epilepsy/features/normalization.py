"""Leakage-safe train-fitted EEG normalization."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from math import ceil
from typing import Any

import torch


class RobustChannelNormalizer:
    """Per-channel median/IQR normalizer fitted exclusively on a train loader.

    At most ``max_values_per_channel`` deterministically sampled values are kept,
    which bounds memory for 30-second CHB-MIT windows. The fitted state is stored
    in the model checkpoint and reused unchanged for validation, test, and tools.
    """

    def __init__(
        self,
        max_values_per_channel: int = 200_000,
        eps: float = 1e-6,
        fit_seed: int = 42,
    ) -> None:
        if max_values_per_channel < 100:
            raise ValueError("max_values_per_channel must be at least 100")
        self.max_values_per_channel = int(max_values_per_channel)
        self.eps = float(eps)
        self.fit_seed = int(fit_seed)
        self.center: torch.Tensor | None = None
        self.scale: torch.Tensor | None = None

    @property
    def fitted(self) -> bool:
        return self.center is not None and self.scale is not None

    def fit(self, loader: Iterable[Mapping[str, Any]]) -> "RobustChannelNormalizer":
        samples: list[list[torch.Tensor]] | None = None
        try:
            number_of_batches = len(loader)  # type: ignore[arg-type]
        except (TypeError, AttributeError):
            number_of_batches = None
        per_batch_quota = (
            ceil(self.max_values_per_channel / max(number_of_batches, 1))
            if number_of_batches is not None
            else min(self.max_values_per_channel, 4096)
        )
        for batch in loader:
            raw = torch.as_tensor(batch["raw"], dtype=torch.float32).detach().cpu()
            if raw.ndim != 3:
                raise ValueError("training batches must contain raw with shape [B, C, T]")
            channels = raw.shape[1]
            if samples is None:
                samples = [[] for _ in range(channels)]
            elif len(samples) != channels:
                raise ValueError("channel count changed while fitting the normalizer")
            mask_value = batch.get("channel_mask")
            mask = (
                torch.ones(raw.shape[:2], dtype=torch.bool)
                if mask_value is None
                else torch.as_tensor(mask_value, dtype=torch.bool).cpu()
            )
            for channel in range(channels):
                valid_examples = mask[:, channel]
                values = raw[valid_examples, channel].reshape(-1)
                values = values[torch.isfinite(values)]
                if not values.numel():
                    continue
                take = min(per_batch_quota, values.numel())
                if take < values.numel():
                    indices = torch.linspace(0, values.numel() - 1, take).long()
                    values = values[indices]
                samples[channel].append(values)
        if not samples:
            raise ValueError("cannot fit normalizer from an empty training loader")
        center, scale = [], []
        for channel_samples in samples:
            if not channel_samples:
                center.append(torch.tensor(0.0))
                scale.append(torch.tensor(1.0))
                continue
            values = torch.cat(channel_samples)
            if values.numel() > self.max_values_per_channel:
                indices = torch.linspace(
                    0, values.numel() - 1, self.max_values_per_channel
                ).long()
                values = values[indices]
            quantiles = torch.quantile(values, torch.tensor([0.25, 0.5, 0.75]))
            channel_scale = (quantiles[2] - quantiles[0]) / 1.349
            if not torch.isfinite(channel_scale) or channel_scale < self.eps:
                channel_scale = values.std(unbiased=False).clamp_min(self.eps)
            center.append(quantiles[1])
            scale.append(channel_scale)
        self.center = torch.stack(center).float()
        self.scale = torch.stack(scale).float().clamp_min(self.eps)
        return self

    def transform(
        self, raw: torch.Tensor, channel_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if not self.fitted:
            raise RuntimeError("normalizer must be fitted before transform")
        assert self.center is not None and self.scale is not None
        if raw.ndim != 3 or raw.shape[1] != self.center.numel():
            raise ValueError("raw shape does not match fitted channel statistics")
        center = self.center.to(device=raw.device, dtype=raw.dtype).view(1, -1, 1)
        scale = self.scale.to(device=raw.device, dtype=raw.dtype).view(1, -1, 1)
        normalized = (raw - center) / scale
        if channel_mask is not None:
            normalized = normalized * channel_mask.to(raw.dtype).unsqueeze(-1)
        return normalized

    __call__ = transform

    def state_dict(self) -> dict[str, Any]:
        if not self.fitted:
            raise RuntimeError("cannot serialize an unfitted normalizer")
        assert self.center is not None and self.scale is not None
        return {
            "type": "robust_channel_iqr",
            "center": self.center.clone(),
            "scale": self.scale.clone(),
            "eps": self.eps,
            "max_values_per_channel": self.max_values_per_channel,
            "fit_seed": self.fit_seed,
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "RobustChannelNormalizer":
        if state.get("type") != "robust_channel_iqr":
            raise ValueError(f"unsupported normalizer type: {state.get('type')}")
        normalizer = cls(
            max_values_per_channel=int(state.get("max_values_per_channel", 200_000)),
            eps=float(state.get("eps", 1e-6)),
            fit_seed=int(state.get("fit_seed", 42)),
        )
        normalizer.center = torch.as_tensor(state["center"], dtype=torch.float32).cpu()
        normalizer.scale = torch.as_tensor(state["scale"], dtype=torch.float32).cpu()
        if normalizer.center.ndim != 1 or normalizer.scale.shape != normalizer.center.shape:
            raise ValueError("invalid normalizer tensors in checkpoint")
        return normalizer
