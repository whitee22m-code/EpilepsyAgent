"""Canonical CHB-MIT channel names and label matching."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass


STANDARD_18_BIPOLAR_CHANNELS: tuple[str, ...] = (
    "FP1-F7",
    "F7-T7",
    "T7-P7",
    "P7-O1",
    "FP1-F3",
    "F3-C3",
    "C3-P3",
    "P3-O1",
    "FP2-F4",
    "F4-C4",
    "C4-P4",
    "P4-O2",
    "FP2-F8",
    "F8-T8",
    "T8-P8",
    "P8-O2",
    "FZ-CZ",
    "CZ-PZ",
)

EXPLICITLY_EXCLUDED_RECORDS: dict[str, str] = {
    "chb12/chb12_27.edf": "non_bipolar_cs2_reference_montage",
    "chb12/chb12_28.edf": "non_bipolar_cs2_reference_montage",
    "chb12/chb12_29.edf": "non_bipolar_cs2_reference_montage",
}


def normalize_channel_label(label: str) -> str:
    """Normalize harmless EDF label variants without changing polarity."""

    value = label.strip().upper().replace("\u2013", "-").replace("\u2014", "-")
    value = re.sub(r"^(EEG|POLY)\s+", "", value)
    value = re.sub(r"\s+", "", value)
    value = re.sub(r"-(REF|LE)$", "", value)
    return value.strip(".")


@dataclass(frozen=True)
class ChannelSelection:
    """Mapping from canonical channel order to EDF signal indices."""

    selected_indices: tuple[int, ...]
    normalized_to_original: dict[str, str]
    original_to_normalized: dict[str, str]
    missing_channels: tuple[str, ...]
    duplicate_channels: dict[str, tuple[int, ...]]
    required_channels: tuple[str, ...]

    @property
    def is_complete(self) -> bool:
        return not self.missing_channels and len(self.selected_indices) == len(
            self.required_channels
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "selected_indices": list(self.selected_indices),
            "normalized_to_original": dict(self.normalized_to_original),
            "original_to_normalized": dict(self.original_to_normalized),
            "missing_channels": list(self.missing_channels),
            "duplicate_channels": {
                key: list(value) for key, value in self.duplicate_channels.items()
            },
            "required_channels": list(self.required_channels),
        }


def select_standard_channels(
    labels: Sequence[str] | Iterable[str],
    required: Sequence[str] = STANDARD_18_BIPOLAR_CHANNELS,
) -> ChannelSelection:
    """Select the first exact normalized match for each required channel."""

    original_labels = tuple(str(item).strip() for item in labels)
    matches: dict[str, list[int]] = {}
    original_to_normalized: dict[str, str] = {}
    for index, original in enumerate(original_labels):
        normalized = normalize_channel_label(original)
        original_to_normalized[original] = normalized
        matches.setdefault(normalized, []).append(index)

    required_normalized = tuple(normalize_channel_label(item) for item in required)
    missing = tuple(item for item in required_normalized if item not in matches)
    indices = tuple(matches[item][0] for item in required_normalized if item in matches)
    normalized_to_original = {
        item: original_labels[matches[item][0]]
        for item in required_normalized
        if item in matches
    }
    duplicates = {
        item: tuple(matches[item])
        for item in required_normalized
        if len(matches.get(item, ())) > 1
    }
    return ChannelSelection(
        selected_indices=indices,
        normalized_to_original=normalized_to_original,
        original_to_normalized=original_to_normalized,
        missing_channels=missing,
        duplicate_channels=duplicates,
        required_channels=required_normalized,
    )
