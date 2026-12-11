"""Versioned, validated checkpoints for training and Agent inference."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch


CHECKPOINT_FORMAT = "epilepsy-agent-seizure-predictor"
CHECKPOINT_VERSION = 1
REQUIRED_KEYS = {
    "format",
    "schema_version",
    "model_config",
    "model_state",
    "preprocessing",
    "decision",
    "training",
    "metrics",
}


def validate_checkpoint(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    missing = REQUIRED_KEYS.difference(checkpoint)
    if missing:
        raise ValueError(f"checkpoint is missing required keys: {sorted(missing)}")
    if checkpoint["format"] != CHECKPOINT_FORMAT:
        raise ValueError(f"unsupported checkpoint format: {checkpoint['format']!r}")
    if checkpoint["schema_version"] != CHECKPOINT_VERSION:
        raise ValueError(
            f"unsupported checkpoint schema version {checkpoint['schema_version']}; "
            f"expected {CHECKPOINT_VERSION}"
        )
    if not isinstance(checkpoint["model_config"], Mapping):
        raise ValueError("checkpoint model_config must be a mapping")
    if not isinstance(checkpoint["model_state"], Mapping):
        raise ValueError("checkpoint model_state must be a state-dict mapping")
    preprocessing = checkpoint["preprocessing"]
    if not isinstance(preprocessing, Mapping):
        raise ValueError("checkpoint preprocessing must be a mapping")
    channel_names = preprocessing.get("channel_names")
    if channel_names is not None:
        expected_channels = int(checkpoint["model_config"].get("in_channels", -1))
        if not isinstance(channel_names, (list, tuple)) or len(channel_names) != expected_channels:
            raise ValueError("checkpoint channel_names do not match model in_channels")
    signal_transform = preprocessing.get("signal_transform")
    valid_raw = signal_transform == "none_raw_physical_uv"
    valid_bandpass = (
        isinstance(signal_transform, Mapping)
        and signal_transform.get("name") == "butterworth_bandpass"
        and signal_transform.get("zero_phase") is True
        and float(signal_transform.get("low_hz", -1)) > 0
        and float(signal_transform.get("high_hz", -1)) > float(signal_transform.get("low_hz", -1))
    )
    if not (valid_raw or valid_bandpass):
        raise ValueError("unsupported or missing preprocessing.signal_transform")
    if preprocessing.get("normalization") == "train_only_channel_robust_zscore":
        normalizer_state = preprocessing.get("normalizer_state")
        if not isinstance(normalizer_state, Mapping):
            raise ValueError("train-only normalization requires normalizer_state")
        if normalizer_state.get("center") is None or normalizer_state.get("scale") is None:
            raise ValueError("normalizer_state must contain center and scale")
    decision = checkpoint["decision"]
    if not isinstance(decision, Mapping):
        raise ValueError("checkpoint decision must be a mapping")
    threshold = float(decision.get("threshold", -1.0))
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("checkpoint decision threshold must be in [0,1]")
    training = checkpoint["training"]
    if not isinstance(training, Mapping):
        raise ValueError("checkpoint training metadata must be a mapping")
    if training.get("selection_split") != "validation":
        raise ValueError("checkpoint selection_split must be validation")
    if training.get("test_used_for_selection") is not False:
        raise ValueError("checkpoint must attest that test was not used for selection")
    return dict(checkpoint)


def load_checkpoint(
    path: str | os.PathLike[str], map_location: str | torch.device = "cpu"
) -> dict[str, Any]:
    checkpoint_path = Path(path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    try:
        payload = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    except TypeError:  # torch < 2.0 compatibility
        payload = torch.load(checkpoint_path, map_location=map_location)
    if not isinstance(payload, Mapping):
        raise ValueError("checkpoint payload must be a mapping")
    return validate_checkpoint(payload)


def save_checkpoint(path: str | os.PathLike[str], checkpoint: Mapping[str, Any]) -> Path:
    payload = validate_checkpoint(checkpoint)
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    return destination


def make_checkpoint(
    *,
    model_config: Mapping[str, Any],
    model_state: Mapping[str, Any],
    preprocessing: Mapping[str, Any],
    decision: Mapping[str, Any],
    training: Mapping[str, Any],
    metrics: Mapping[str, Any],
    optimizer_state: Mapping[str, Any] | None = None,
    scheduler_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "format": CHECKPOINT_FORMAT,
        "schema_version": CHECKPOINT_VERSION,
        "model_config": dict(model_config),
        "model_state": dict(model_state),
        "preprocessing": dict(preprocessing),
        "decision": dict(decision),
        "training": dict(training),
        "metrics": dict(metrics),
        "optimizer_state": dict(optimizer_state) if optimizer_state is not None else None,
        "scheduler_state": dict(scheduler_state) if scheduler_state is not None else None,
    }
