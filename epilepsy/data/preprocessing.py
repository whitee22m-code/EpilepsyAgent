"""Shared train/runtime preprocessing for calibrated EDF windows."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Sequence

from .channels import STANDARD_18_BIPOLAR_CHANNELS
from .edf import EDFWindow, read_edf_header, read_edf_window


@dataclass(frozen=True)
class BandpassConfig:
    low_hz: float = 0.5
    high_hz: float = 45.0
    order: int = 4
    zero_phase: bool = True
    context_seconds: float = 10.0
    edge_mode: str = "reflect"

    def validate(self, sample_rate_hz: float) -> None:
        if not 0 < self.low_hz < self.high_hz < sample_rate_hz / 2:
            raise ValueError("Bandpass frequencies must satisfy 0 < low < high < Nyquist")
        if self.order < 1:
            raise ValueError("Bandpass order must be positive")
        if not self.zero_phase:
            raise ValueError("Protocol v1 requires zero-phase filtering")
        if self.context_seconds < 0:
            raise ValueError("context_seconds cannot be negative")
        if self.edge_mode != "reflect":
            raise ValueError("Only deterministic reflect edge handling is supported")


DEFAULT_BANDPASS_CONFIG = BandpassConfig()

_FILTERED_RECORD_CACHE: dict[tuple[Any, ...], tuple[Any, Any, dict[str, Any]]] = {}
_FILTERED_RECORD_LOCKS: dict[tuple[Any, ...], Lock] = {}
_FILTERED_RECORD_LOCKS_GUARD = Lock()


def bandpass_filter_window(
    data: Any,
    sample_rate_hz: float,
    config: BandpassConfig | None = None,
) -> Any:
    """Apply the protocol filter to a channel-first array without silent fallback."""

    config = config or DEFAULT_BANDPASS_CONFIG
    config.validate(float(sample_rate_hz))
    try:
        import numpy as np
        from scipy.signal import butter, sosfiltfilt
    except ImportError as exc:
        raise ImportError(
            "0.5-45 Hz zero-phase filtering requires numpy and scipy; "
            "raw fallback is intentionally disabled"
        ) from exc
    array = np.asarray(data, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] < 2:
        raise ValueError(f"Expected channel-first [C,T] data, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("Cannot filter non-finite EEG samples")
    sos = butter(
        config.order,
        [config.low_hz, config.high_hz],
        btype="bandpass",
        fs=float(sample_rate_hz),
        output="sos",
    )
    return sosfiltfilt(sos, array, axis=-1).astype(np.float32, copy=False)


def read_preprocessed_edf_window(
    path: str | Path,
    start_seconds: float,
    duration_seconds: float = 30.0,
    channels: Sequence[str] = STANDARD_18_BIPOLAR_CHANNELS,
    filter_config: BandpassConfig | None = None,
) -> EDFWindow:
    """Read with temporal context, zero-phase filter, then crop the target window."""

    config = filter_config or DEFAULT_BANDPASS_CONFIG
    header = read_edf_header(path)
    target_start = float(start_seconds)
    target_end = target_start + float(duration_seconds)
    if target_start < 0 or target_end > header.duration_seconds + 1e-9:
        raise ValueError("Requested preprocessing window exceeds the EDF boundary")
    rate = header.sampling_rates_hz[0]
    config.validate(rate)
    requested_context_samples = round(config.context_seconds * rate)
    available_left_samples = min(round(target_start * rate), requested_context_samples)
    available_right_samples = min(
        round((header.duration_seconds - target_end) * rate), requested_context_samples
    )
    left_padding_samples = requested_context_samples - available_left_samples
    right_padding_samples = requested_context_samples - available_right_samples
    extended_start = target_start - available_left_samples / rate
    extended_duration = (
        available_left_samples
        + round(duration_seconds * rate)
        + available_right_samples
    ) / rate
    extended = read_edf_window(
        path,
        start_seconds=extended_start,
        duration_seconds=extended_duration,
        channels=channels,
    )
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("Shared EDF preprocessing requires numpy") from exc
    padded = np.asarray(extended.data, dtype=np.float32)
    if left_padding_samples or right_padding_samples:
        padded = np.pad(
            padded,
            ((0, 0), (left_padding_samples, right_padding_samples)),
            mode=config.edge_mode,
        )
    filtered = bandpass_filter_window(padded, rate, config)
    crop_start = left_padding_samples + available_left_samples
    crop_samples = round(duration_seconds * rate)
    cropped = filtered[:, crop_start : crop_start + crop_samples]
    if cropped.shape != (len(channels), crop_samples):
        raise RuntimeError(
            f"Filtered crop has unexpected shape {cropped.shape}; "
            f"expected {(len(channels), crop_samples)}"
        )
    metadata = dict(extended.metadata)
    metadata.update(
        {
            "start_seconds": target_start,
            "end_seconds": target_end,
            "duration_seconds": float(duration_seconds),
            "sample_count": crop_samples,
            "preprocessing": {
                "name": "butterworth_bandpass",
                "implementation": "scipy.signal.butter+sosfiltfilt",
                **asdict(config),
                "requested_context_samples_per_side": requested_context_samples,
                "available_left_context_samples": available_left_samples,
                "available_right_context_samples": available_right_samples,
                "left_reflect_padding_samples": left_padding_samples,
                "right_reflect_padding_samples": right_padding_samples,
                "filtered_before_window_crop": True,
            },
        }
    )
    return EDFWindow(data=cropped, metadata=metadata)


def read_preprocessed_edf_windows(
    path: str | Path,
    requests: Sequence[tuple[float, float]],
    channels: Sequence[str] = STANDARD_18_BIPOLAR_CHANNELS,
    filter_config: BandpassConfig | None = None,
) -> tuple[EDFWindow, ...]:
    """Read one EDF once and preprocess several windows with identical semantics."""

    if not requests:
        return ()
    config = filter_config or DEFAULT_BANDPASS_CONFIG
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("Shared EDF preprocessing requires numpy") from exc
    source = Path(path).expanduser().resolve()
    stat = source.stat()
    cache_key = (
        str(source),
        stat.st_size,
        stat.st_mtime_ns,
        tuple(channels),
        config,
    )
    with _FILTERED_RECORD_LOCKS_GUARD:
        record_lock = _FILTERED_RECORD_LOCKS.setdefault(cache_key, Lock())
    with record_lock:
        cached = _FILTERED_RECORD_CACHE.get(cache_key)
        cache_hit = cached is not None
        if cached is None:
            header = read_edf_header(source)
            rate = header.sampling_rates_hz[0]
            config.validate(rate)
            full = read_edf_window(
                source,
                start_seconds=0.0,
                duration_seconds=header.duration_seconds,
                channels=channels,
            )
            full_data = np.asarray(full.data, dtype=np.float32)
            requested_context_samples = round(config.context_seconds * rate)
            padded_full = np.pad(
                full_data,
                ((0, 0), (requested_context_samples, requested_context_samples)),
                mode=config.edge_mode,
            )
            filtered_padded = bandpass_filter_window(padded_full, rate, config)
            filtered_record = filtered_padded[
                :,
                requested_context_samples : requested_context_samples
                + full_data.shape[1],
            ]
            cached = (header, filtered_record, dict(full.metadata))
            _FILTERED_RECORD_CACHE[cache_key] = cached
        header, filtered_record, full_metadata = cached
    rate = header.sampling_rates_hz[0]
    requested_context_samples = round(config.context_seconds * rate)
    output: list[EDFWindow] = []
    for start_seconds, duration_seconds in requests:
        target_start = float(start_seconds)
        duration = float(duration_seconds)
        target_end = target_start + duration
        if target_start < 0 or target_end > header.duration_seconds + 1e-9:
            raise ValueError("Requested preprocessing window exceeds the EDF boundary")
        target_start_sample = round(target_start * rate)
        crop_samples = round(duration * rate)
        available_left_samples = min(
            target_start_sample,
            requested_context_samples,
        )
        available_right_samples = min(
            round((header.duration_seconds - target_end) * rate),
            requested_context_samples,
        )
        left_padding_samples = requested_context_samples - available_left_samples
        right_padding_samples = requested_context_samples - available_right_samples
        cropped = filtered_record[
            :,
            target_start_sample : target_start_sample + crop_samples,
        ]
        if cropped.shape != (len(channels), crop_samples):
            raise RuntimeError(
                f"Filtered crop has unexpected shape {cropped.shape}; "
                f"expected {(len(channels), crop_samples)}"
            )
        metadata = dict(full_metadata)
        metadata.update(
            {
                "start_seconds": target_start,
                "end_seconds": target_end,
                "duration_seconds": duration,
                "sample_count": crop_samples,
                "preprocessing": {
                    "name": "butterworth_bandpass",
                    "implementation": "scipy.signal.butter+sosfiltfilt",
                    **asdict(config),
                    "requested_context_samples_per_side": requested_context_samples,
                    "available_left_context_samples": available_left_samples,
                    "available_right_context_samples": available_right_samples,
                    "left_reflect_padding_samples": left_padding_samples,
                    "right_reflect_padding_samples": right_padding_samples,
                    "filtered_before_window_crop": True,
                    "record_grouped_read": True,
                    "record_cache_hit": cache_hit,
                    "filter_scope": "full_record",
                    "record_left_reflect_padding_samples": requested_context_samples,
                    "record_right_reflect_padding_samples": requested_context_samples,
                },
            }
        )
        output.append(EDFWindow(data=cropped, metadata=metadata))
    return tuple(output)
