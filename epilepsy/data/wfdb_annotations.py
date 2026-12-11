"""Dependency-free parser for CHB-MIT ``.edf.seizures`` sidecars."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class WFDBSeizureAnnotation:
    start_seconds: float
    end_seconds: float

    def to_dict(self) -> dict[str, float]:
        return {
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
        }


@dataclass(frozen=True)
class WFDBAnnotationResult:
    time_resolution_hz: float | None
    annotations: tuple[WFDBSeizureAnnotation, ...]
    warnings: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return self.time_resolution_hz is not None and not self.warnings

    def to_dict(self) -> dict[str, object]:
        return {
            "time_resolution_hz": self.time_resolution_hz,
            "annotations": [item.to_dict() for item in self.annotations],
            "warnings": list(self.warnings),
            "ok": self.ok,
        }


_TIME_RESOLUTION_RE = re.compile(rb"##\s*time resolution:\s*([0-9.]+)", re.I)


def _signed_skip(high: int, low: int) -> int:
    value = (high << 16) | low
    return value - (1 << 32) if value & (1 << 31) else value


def parse_seizure_sidecar(path: str | Path) -> WFDBAnnotationResult:
    """Parse sidecar ticks; CHB-MIT uses ``SKIP`` deltas and labels 32/33."""

    source = Path(path)
    data = source.read_bytes()
    warnings: list[str] = []
    resolution_match = _TIME_RESOLUTION_RE.search(data)
    resolution = float(resolution_match.group(1)) if resolution_match else None
    if resolution is None or resolution <= 0:
        warnings.append("missing_time_resolution")

    position = 0
    ticks = 0
    starts: list[float] = []
    ends: list[float] = []
    while position + 2 <= len(data):
        word = int.from_bytes(data[position : position + 2], "little")
        position += 2
        label = word >> 10
        interval = word & 0x3FF
        if word == 0:
            break
        if label == 59:  # SKIP: next four bytes are high/low uint16 delta.
            if position + 4 > len(data):
                warnings.append("truncated_skip_payload")
                break
            high = int.from_bytes(data[position : position + 2], "little")
            low = int.from_bytes(data[position + 2 : position + 4], "little")
            position += 4
            ticks += _signed_skip(high, low)
            continue
        if label == 63:  # AUX: interval is byte length, payload is even padded.
            payload_length = interval
            padded_length = payload_length + (payload_length % 2)
            if position + padded_length > len(data):
                warnings.append("truncated_aux_payload")
                break
            position += padded_length
            continue
        ticks += interval
        if label == 32:
            starts.append(float(ticks) / resolution if resolution else float(ticks))
        elif label == 33:
            ends.append(float(ticks) / resolution if resolution else float(ticks))

    if len(starts) != len(ends):
        warnings.append("unpaired_seizure_annotation")
    annotations = tuple(
        WFDBSeizureAnnotation(start, end)
        for start, end in zip(starts, ends)
        if end > start
    )
    if len(annotations) != len(starts):
        warnings.append("non_positive_seizure_annotation")
    return WFDBAnnotationResult(resolution, annotations, tuple(sorted(set(warnings))))


def compare_summary_and_sidecar(
    summary_seizures: list[dict[str, float]],
    sidecar: WFDBAnnotationResult,
    *,
    tolerance_seconds: float = 1.0 / 256.0,
) -> tuple[bool, list[str]]:
    """Compare ordered onset/offset pairs and retain detailed mismatch reasons."""

    warnings = list(sidecar.warnings)
    if len(summary_seizures) != len(sidecar.annotations):
        warnings.append("summary_sidecar_seizure_count_mismatch")
        return False, sorted(set(warnings))
    for index, (summary, annotation) in enumerate(
        zip(summary_seizures, sidecar.annotations)
    ):
        if abs(float(summary["start_seconds"]) - annotation.start_seconds) > tolerance_seconds:
            warnings.append(f"summary_sidecar_onset_mismatch_{index + 1}")
        if abs(float(summary["end_seconds"]) - annotation.end_seconds) > tolerance_seconds:
            warnings.append(f"summary_sidecar_end_mismatch_{index + 1}")
    return not warnings, sorted(set(warnings))
