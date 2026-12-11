"""Small EDF/EDF+ reader for metadata and lazy CHB-MIT windows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .channels import STANDARD_18_BIPOLAR_CHANNELS, select_standard_channels


def _ascii(value: bytes) -> str:
    return value.decode("latin-1", errors="replace").strip()


def _number(value: bytes, kind: type[int] | type[float], field: str) -> int | float:
    text = _ascii(value)
    try:
        return kind(text)
    except ValueError as exc:
        raise ValueError(f"Invalid EDF {field}: {text!r}") from exc


def _parse_signal_field(raw: bytes, width: int, count: int) -> list[str]:
    return [_ascii(raw[index * width : (index + 1) * width]) for index in range(count)]


@dataclass(frozen=True)
class EDFHeader:
    path: str
    version: str
    patient_id: str
    recording_id: str
    start_date: str
    start_time: str
    header_bytes: int
    num_records: int
    record_duration_seconds: float
    num_signals: int
    labels: tuple[str, ...]
    physical_dimensions: tuple[str, ...]
    physical_minimums: tuple[float, ...]
    physical_maximums: tuple[float, ...]
    digital_minimums: tuple[int, ...]
    digital_maximums: tuple[int, ...]
    samples_per_record: tuple[int, ...]

    @property
    def duration_seconds(self) -> float:
        return self.num_records * self.record_duration_seconds

    @property
    def sampling_rates_hz(self) -> tuple[float, ...]:
        return tuple(value / self.record_duration_seconds for value in self.samples_per_record)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "patient_id": self.patient_id,
            "recording_id": self.recording_id,
            "start_date": self.start_date,
            "start_time": self.start_time,
            "header_bytes": self.header_bytes,
            "num_records": self.num_records,
            "record_duration_seconds": self.record_duration_seconds,
            "num_signals": self.num_signals,
            "labels": list(self.labels),
            "physical_dimensions": list(self.physical_dimensions),
            "physical_minimums": list(self.physical_minimums),
            "physical_maximums": list(self.physical_maximums),
            "digital_minimums": list(self.digital_minimums),
            "digital_maximums": list(self.digital_maximums),
            "samples_per_record": list(self.samples_per_record),
            "sampling_rates_hz": list(self.sampling_rates_hz),
            "duration_seconds": self.duration_seconds,
        }


@dataclass(frozen=True)
class EDFWindow:
    data: Any
    metadata: dict[str, Any]


def read_edf_header(path: str | Path) -> EDFHeader:
    """Read fixed and signal EDF headers without touching signal samples."""

    source = Path(path)
    with source.open("rb") as handle:
        fixed = handle.read(256)
        if len(fixed) != 256:
            raise ValueError(f"Truncated EDF fixed header: {source}")
        num_signals = int(_number(fixed[252:256], int, "num_signals"))
        signal = handle.read(num_signals * 256)
    if len(signal) != num_signals * 256:
        raise ValueError(f"Truncated EDF signal header: {source}")

    offset = 0

    def take(width: int) -> list[str]:
        nonlocal offset
        values = _parse_signal_field(
            signal[offset : offset + width * num_signals], width, num_signals
        )
        offset += width * num_signals
        return values

    labels = take(16)
    take(80)  # transducer type
    dimensions = take(8)
    physical_minimums = tuple(float(item) for item in take(8))
    physical_maximums = tuple(float(item) for item in take(8))
    digital_minimums = tuple(int(item) for item in take(8))
    digital_maximums = tuple(int(item) for item in take(8))
    take(80)  # prefiltering
    samples_per_record = tuple(int(item) for item in take(8))
    take(32)  # reserved

    return EDFHeader(
        path=str(source),
        version=_ascii(fixed[0:8]),
        patient_id=_ascii(fixed[8:88]),
        recording_id=_ascii(fixed[88:168]),
        start_date=_ascii(fixed[168:176]),
        start_time=_ascii(fixed[176:184]),
        header_bytes=int(_number(fixed[184:192], int, "header_bytes")),
        num_records=int(_number(fixed[236:244], int, "num_records")),
        record_duration_seconds=float(
            _number(fixed[244:252], float, "record_duration_seconds")
        ),
        num_signals=num_signals,
        labels=tuple(labels),
        physical_dimensions=tuple(dimensions),
        physical_minimums=physical_minimums,
        physical_maximums=physical_maximums,
        digital_minimums=digital_minimums,
        digital_maximums=digital_maximums,
        samples_per_record=samples_per_record,
    )


def read_edf_window(
    path: str | Path,
    start_seconds: float,
    duration_seconds: float = 30.0,
    channels: Sequence[str] = STANDARD_18_BIPOLAR_CHANNELS,
) -> EDFWindow:
    """Read and calibrate one window while leaving the rest of the EDF on disk."""

    source = Path(path)
    header = read_edf_header(source)
    selection = select_standard_channels(header.labels, channels)
    if not selection.is_complete:
        raise ValueError(
            f"EDF is missing required channels {selection.missing_channels}: {source}"
        )
    rates = [header.sampling_rates_hz[index] for index in selection.selected_indices]
    if not rates or any(abs(rate - rates[0]) > 1e-6 for rate in rates):
        raise ValueError(f"Selected EDF channels have inconsistent sampling rates: {source}")
    rate = rates[0]
    start_sample = round(float(start_seconds) * rate)
    sample_count = round(float(duration_seconds) * rate)
    if start_sample < 0 or sample_count <= 0:
        raise ValueError("Window start must be non-negative and duration must be positive")
    if start_sample + sample_count > round(header.duration_seconds * rate):
        raise ValueError("Requested window exceeds the EDF recording boundary")
    if header.record_duration_seconds <= 0:
        raise ValueError("EDF record duration must be positive")
    if any(
        abs(item / header.record_duration_seconds - rate) > 1e-6
        for item in header.samples_per_record
    ):
        raise ValueError("Variable-rate EDF signals are not supported by the built-in reader")

    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("EDF window reading requires numpy") from exc
    samples_per_record = header.samples_per_record[0]
    first_record = start_sample // samples_per_record
    last_record = (start_sample + sample_count - 1) // samples_per_record
    record_count = last_record - first_record + 1
    first_offset = start_sample - first_record * samples_per_record
    record_size = sum(header.samples_per_record) * 2
    with source.open("rb") as handle:
        handle.seek(header.header_bytes + first_record * record_size)
        raw = handle.read(record_count * record_size)
    if len(raw) != record_count * record_size:
        raise ValueError(f"Truncated EDF data record: {source}")
    digital = np.frombuffer(raw, dtype="<i2").reshape(
        record_count,
        header.num_signals,
        samples_per_record,
    )
    selected = digital[:, selection.selected_indices, :].transpose(1, 0, 2)
    selected = selected.reshape(len(selection.selected_indices), -1)
    selected = selected[:, first_offset : first_offset + sample_count].astype(
        np.float64,
        copy=False,
    )
    signal_indices = np.asarray(selection.selected_indices)
    digital_min = np.asarray(header.digital_minimums, dtype=np.float64)[signal_indices, None]
    digital_max = np.asarray(header.digital_maximums, dtype=np.float64)[signal_indices, None]
    if np.any(digital_max == digital_min):
        raise ValueError(f"Selected EDF signal has zero digital range: {source}")
    physical_min = np.asarray(header.physical_minimums, dtype=np.float64)[
        signal_indices, None
    ]
    physical_max = np.asarray(header.physical_maximums, dtype=np.float64)[
        signal_indices, None
    ]
    scale = (physical_max - physical_min) / (digital_max - digital_min)
    data: Any = ((selected - digital_min) * scale + physical_min).astype(
        np.float32,
        copy=False,
    )
    if data.shape != (len(selection.selected_indices), sample_count):
        raise ValueError(f"Truncated EDF signal data: {source}")
    return EDFWindow(
        data=data,
        metadata={
            "path": str(source),
            "start_seconds": float(start_seconds),
            "end_seconds": float(start_seconds) + float(duration_seconds),
            "duration_seconds": float(duration_seconds),
            "sample_rate_hz": rate,
            "sample_count": sample_count,
            "channel_names": list(channels),
            "source_channel_indices": list(selection.selected_indices),
            "source_channel_labels": [
                header.labels[index] for index in selection.selected_indices
            ],
            "physical_unit": header.physical_dimensions[selection.selected_indices[0]],
            "reader_backend": "numpy_vectorized",
        },
    )
