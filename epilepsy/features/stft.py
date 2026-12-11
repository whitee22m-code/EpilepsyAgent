"""Time-frequency feature extraction implemented with native PyTorch."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def frequency_bin_mask(
    sample_rate_hz: int,
    n_fft: int,
    low_hz: float,
    high_hz: float,
) -> torch.Tensor:
    """Return the inclusive rFFT-bin mask for a validated frequency interval."""

    if sample_rate_hz < 1 or n_fft < 4:
        raise ValueError("sample_rate_hz must be positive and n_fft must be at least 4")
    nyquist = sample_rate_hz / 2.0
    if not 0.0 <= low_hz < high_hz <= nyquist:
        raise ValueError(
            f"frequency interval must satisfy 0 <= low < high <= {nyquist:g} Hz"
        )
    frequencies = torch.fft.rfftfreq(n_fft, d=1.0 / sample_rate_hz)
    return (frequencies >= low_hz) & (frequencies <= high_hz)


class LogSTFT(nn.Module):
    """Convert ``[batch, channels, time]`` EEG into log-magnitude spectra.

    The transform remains in the computation graph. Short inputs are padded to
    ``n_fft`` so unit tests and short online buffers have predictable behavior.
    """

    def __init__(
        self,
        n_fft: int = 128,
        hop_length: int = 32,
        win_length: int | None = None,
        power: float = 1.0,
        center: bool = False,
    ) -> None:
        super().__init__()
        if n_fft < 4:
            raise ValueError("n_fft must be at least 4")
        if hop_length < 1:
            raise ValueError("hop_length must be positive")
        if power <= 0:
            raise ValueError("power must be positive")
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.win_length = int(win_length or n_fft)
        self.power = float(power)
        self.center = bool(center)
        if self.win_length > self.n_fft:
            raise ValueError("win_length cannot exceed n_fft")
        self.register_buffer("window", torch.hann_window(self.win_length), persistent=False)

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        if raw.ndim != 3:
            raise ValueError(f"raw must have shape [B, C, T], got {tuple(raw.shape)}")
        batch, channels, samples = raw.shape
        if samples < self.n_fft:
            raw = F.pad(raw, (0, self.n_fft - samples))
        flat = raw.reshape(batch * channels, -1)
        spectrum = torch.stft(
            flat,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window.to(device=raw.device, dtype=raw.dtype),
            center=self.center,
            return_complex=True,
        )
        magnitude = spectrum.abs().clamp_min(torch.finfo(raw.dtype).eps)
        if self.power != 1.0:
            magnitude = magnitude.pow(self.power)
        return torch.log1p(magnitude).reshape(batch, channels, *magnitude.shape[-2:])
