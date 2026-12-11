"""Fail-closed adapter from an EDF record to the heterogeneous MoE checkpoint.

The data and model packages intentionally remain independent.  This adapter is
the only place that knows both contracts:

* ``epilepsy.data.read_edf_window`` returns calibrated physical-uV data [C, T].
* ``epilepsy.models.load_model_from_checkpoint`` rebuilds the MoE model.

Inference is refused when train-only normalization statistics are absent from
the checkpoint.  Applying record-level or test-fitted normalization here would
leak information and invalidate the reported probability.
"""

from __future__ import annotations

import importlib
import inspect
import math
from pathlib import Path
from typing import Any, Callable, Mapping

from agent.context import EEGRecord


DEFAULT_MODEL_LOADER = "epilepsy.models:load_model_from_checkpoint"
DEFAULT_RAW_WINDOW_READER = "epilepsy.data.edf:read_edf_window"
DEFAULT_FILTERED_WINDOW_READER = (
    "epilepsy.data.preprocessing:read_preprocessed_edf_window"
)
DEFAULT_EXPERT_NAMES = (
    "slimseiz_mamba",
    "ta_sts",
    "parallel_cnn",
    "stft_prediction_cnn",
    "connectivity",
)


def _nested(config: Mapping[str, Any], key: str) -> dict[str, Any]:
    value = config.get(key) or {}
    return dict(value) if isinstance(value, Mapping) else {}


def _import_callable(specification: str) -> Callable[..., Any]:
    module_name, separator, attribute_name = specification.partition(":")
    if not separator:
        module_name, separator, attribute_name = specification.rpartition(".")
    if not module_name or not attribute_name:
        raise ValueError(
            f"Callable must use 'module:attribute' syntax: {specification!r}"
        )
    module = importlib.import_module(module_name)
    value = getattr(module, attribute_name)
    if not callable(value):
        raise TypeError(f"Configured object is not callable: {specification}")
    return value


def _call_supported(function: Callable[..., Any], **kwargs: Any) -> Any:
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return function(**kwargs)
    if any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    ):
        return function(**kwargs)
    supported = {name: value for name, value in kwargs.items() if name in signature.parameters}
    return function(**supported)


def _to_python(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _to_python(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_python(item) for item in value]
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return item()
        except (TypeError, ValueError):
            pass
    return str(value)


def _first_scalar(value: Any) -> float | None:
    value = _to_python(value)
    while isinstance(value, list) and value:
        value = value[0]
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _is_microvolt_unit(value: Any) -> bool:
    normalized = (
        str(value or "")
        .strip()
        .lower()
        .replace("\u00b5", "u")
        .replace("\u03bc", "u")
        .replace(" ", "")
    )
    return normalized in {"uv", "microvolt", "microvolts"}


def _failure(code: str, message: str, **extra: Any) -> dict[str, Any]:
    return {
        "status": "unavailable",
        "available": False,
        "failure_reason": {"code": code, "message": message},
        **extra,
    }


def _normalization_stats(checkpoint: Mapping[str, Any]) -> tuple[Any, Any] | None:
    preprocessing = checkpoint.get("preprocessing")
    normalizer_state = (
        preprocessing.get("normalizer_state")
        if isinstance(preprocessing, Mapping)
        else None
    )
    candidates = [
        checkpoint.get("normalization_stats"),
        checkpoint.get("normalization"),
        normalizer_state,
        preprocessing,
        (_nested(checkpoint, "data_config")).get("normalization_stats"),
    ]
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            continue
        center = (
            candidate.get("center")
            if candidate.get("center") is not None
            else candidate.get("median")
        )
        scale = (
            candidate.get("scale")
            if candidate.get("scale") is not None
            else candidate.get("iqr")
        )
        if center is not None and scale is not None:
            return center, scale
    return None


class CheckpointPredictor:
    """Lazy checkpoint predictor with structured unavailability reasons."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        *,
        device: str = "cpu",
        config: Mapping[str, Any] | None = None,
        model_loader: Callable[..., Any] | str | None = None,
        window_reader: Callable[..., Any] | str | None = None,
    ) -> None:
        self.checkpoint_path = str(checkpoint_path or "")
        self.device = str(device or "cpu")
        self.config = dict(config or {})
        self.model_loader = model_loader or DEFAULT_MODEL_LOADER
        # A configured reader is an explicit injection for tests/custom devices.
        # Otherwise the checkpoint's signal_transform selects the shared reader.
        self.window_reader = window_reader
        self._model: Any = None
        self._checkpoint: Mapping[str, Any] | None = None
        self._load_failure: dict[str, Any] | None = None
        self._active_window_reader: str | None = None
        self._active_signal_transform: str | None = None

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | None) -> "CheckpointPredictor":
        config = dict(config or {})
        inference = _nested(config, "inference")
        checkpoint_path = inference.get("checkpoint") or config.get("checkpoint")
        return cls(
            checkpoint_path,
            device=str(inference.get("device") or config.get("device") or "cpu"),
            config=config,
            model_loader=inference.get("model_loader") or DEFAULT_MODEL_LOADER,
            window_reader=inference.get("window_reader"),
        )

    def provenance(self) -> dict[str, Any]:
        checkpoint = Path(self.checkpoint_path).expanduser() if self.checkpoint_path else None
        payload = {
            "checkpoint": str(checkpoint.resolve()) if checkpoint else None,
            "device": self.device,
            "model_loader": (
                self.model_loader if isinstance(self.model_loader, str) else "injected_callable"
            ),
            "window_reader": (
                self.window_reader
                if isinstance(self.window_reader, str)
                else "checkpoint_selected_shared_reader"
                if self.window_reader is None
                else "injected_callable"
            ),
            "validation_status": "checkpoint_inference_non_clinical",
        }
        if checkpoint and checkpoint.is_file():
            stat = checkpoint.stat()
            payload["checkpoint_size_bytes"] = stat.st_size
            payload["checkpoint_mtime_ns"] = stat.st_mtime_ns
        if self._model is not None:
            payload["model_class"] = type(self._model).__name__
        if self._active_window_reader:
            payload["resolved_window_reader"] = self._active_window_reader
        if self._active_signal_transform:
            payload["resolved_signal_transform"] = self._active_signal_transform
        return payload

    def _load(self) -> dict[str, Any] | None:
        if self._model is not None:
            return None
        if self._load_failure is not None:
            return self._load_failure
        if not self.checkpoint_path:
            self._load_failure = _failure(
                "checkpoint_not_configured",
                "No inference.checkpoint path is configured.",
                provenance=self.provenance(),
            )
            return self._load_failure
        checkpoint_path = Path(self.checkpoint_path).expanduser().resolve()
        if not checkpoint_path.is_file():
            self._load_failure = _failure(
                "checkpoint_not_found",
                f"Checkpoint file does not exist: {checkpoint_path}",
                provenance=self.provenance(),
            )
            return self._load_failure
        try:
            loader = (
                _import_callable(self.model_loader)
                if isinstance(self.model_loader, str)
                else self.model_loader
            )
            loaded = _call_supported(
                loader,
                checkpoint_path=str(checkpoint_path),
                device=self.device,
                strict=True,
                config=self.config,
            )
            if isinstance(loaded, tuple) and len(loaded) == 2:
                model, checkpoint = loaded
            else:
                model, checkpoint = loaded, {}
            if model is None:
                raise RuntimeError("Model loader returned None")
            self._model = model
            self._checkpoint = checkpoint if isinstance(checkpoint, Mapping) else {}
        except Exception as exc:
            self._load_failure = _failure(
                "checkpoint_load_failed",
                str(exc),
                provenance=self.provenance(),
            )
            return self._load_failure
        return None

    def _resolve_window(
        self,
        record: EEGRecord,
        start_seconds: float | None,
        end_seconds: float | None,
    ) -> tuple[float, float] | dict[str, Any]:
        protocol = _nested(self.config, "protocol")
        inference = _nested(self.config, "inference")
        window_seconds = float(protocol.get("window_seconds") or 30.0)
        duration = record.duration_seconds
        if start_seconds is None and inference.get("default_start_seconds") is not None:
            start_seconds = float(inference["default_start_seconds"])
        if end_seconds is None and inference.get("default_end_seconds") is not None:
            end_seconds = float(inference["default_end_seconds"])
        if start_seconds is None and end_seconds is None:
            if duration is None:
                return _failure(
                    "record_duration_unknown",
                    "The record duration is required when no inference window is specified.",
                )
            end_seconds = float(duration)
            start_seconds = max(0.0, end_seconds - window_seconds)
        elif start_seconds is None:
            end_seconds = float(end_seconds)
            start_seconds = max(0.0, end_seconds - window_seconds)
        elif end_seconds is None:
            start_seconds = float(start_seconds)
            end_seconds = start_seconds + window_seconds
        else:
            start_seconds = float(start_seconds)
            end_seconds = float(end_seconds)
        if end_seconds <= start_seconds:
            return _failure("invalid_window", "end_seconds must be greater than start_seconds.")
        if duration is not None and end_seconds > float(duration) + 1e-9:
            return _failure(
                "window_out_of_bounds",
                "The requested window exceeds the EDF duration.",
            )
        return start_seconds, end_seconds

    def _resolve_signal_transform(
        self, preprocessing: Mapping[str, Any]
    ) -> tuple[str, Any, str] | dict[str, Any]:
        """Resolve the checkpoint transform and its matching shared EDF reader."""

        signal_transform = preprocessing.get("signal_transform")
        if isinstance(signal_transform, Mapping):
            transform_name = str(
                signal_transform.get("name")
                or signal_transform.get("type")
                or signal_transform.get("kind")
                or ""
            )
            transform_config = dict(signal_transform)
        else:
            transform_name = str(signal_transform or "")
            transform_config = {}

        normalized_name = transform_name.strip().lower()
        if normalized_name in {"none_raw_physical_uv", "raw_physical_uv", "raw"}:
            reader_spec = self.window_reader or DEFAULT_RAW_WINDOW_READER
            return "raw", None, reader_spec

        preprocessing_bandpass = preprocessing.get("bandpass")
        if not isinstance(preprocessing_bandpass, Mapping):
            preprocessing_bandpass = {}
        bandpass_values = {
            key: value
            for key, value in {
                **dict(preprocessing_bandpass),
                **transform_config,
            }.items()
            if key
            in {
                "low_hz",
                "high_hz",
                "order",
                "zero_phase",
                "context_seconds",
                "edge_mode",
            }
        }
        if normalized_name in {
            "butterworth_bandpass",
            "bandpass",
            "bandpass_zero_phase",
            "butterworth_bandpass_zero_phase",
        }:
            required = {
                "low_hz",
                "high_hz",
                "order",
                "zero_phase",
                "context_seconds",
                "edge_mode",
            }
            missing = sorted(required.difference(bandpass_values))
            if missing:
                return _failure(
                    "invalid_signal_transform",
                    "Bandpass signal_transform is missing: " + ", ".join(missing),
                )
            try:
                from epilepsy.data.preprocessing import BandpassConfig

                filter_config = BandpassConfig(**bandpass_values)
                return "bandpass", filter_config, (
                    self.window_reader or DEFAULT_FILTERED_WINDOW_READER
                )
            except (TypeError, ValueError) as exc:
                return _failure(
                    "invalid_signal_transform",
                    f"Invalid bandpass signal_transform configuration: {exc}",
                )

        return _failure(
            "unsupported_signal_transform",
            (
                "Checkpoint signal_transform must explicitly select raw physical-uV "
                "or the shared zero-phase Butterworth bandpass reader."
            ),
        )

    def predict_record(
        self,
        record: EEGRecord,
        *,
        start_seconds: float | None = None,
        end_seconds: float | None = None,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        resolved = self._resolve_window(record, start_seconds, end_seconds)
        if isinstance(resolved, dict):
            return {**resolved, "provenance": self.provenance()}
        start_seconds, end_seconds = resolved
        requested_window = {
            "start_seconds": start_seconds,
            "end_seconds": end_seconds,
            "duration_seconds": end_seconds - start_seconds,
        }

        load_failure = self._load()
        if load_failure is not None:
            return {**load_failure, "requested_window": requested_window}

        checkpoint = self._checkpoint or {}
        preprocessing = checkpoint.get("preprocessing") or {}
        if not isinstance(preprocessing, Mapping):
            return _failure(
                "inference_preprocessor_not_configured",
                "Checkpoint preprocessing metadata is missing or invalid.",
                requested_window=requested_window,
                provenance=self.provenance(),
            )
        stats = _normalization_stats(checkpoint)
        if stats is None:
            return _failure(
                "inference_preprocessor_not_configured",
                (
                    "Checkpoint does not contain train-only channel normalization statistics; "
                    "runtime inference was refused to prevent data leakage."
                ),
                requested_window=requested_window,
                provenance=self.provenance(),
            )
        if preprocessing.get("normalization") != "train_only_channel_robust_zscore":
            return _failure(
                "inference_preprocessor_not_configured",
                (
                    "Checkpoint must declare train_only_channel_robust_zscore "
                    "normalization for protocol-v1 inference."
                ),
                requested_window=requested_window,
                provenance=self.provenance(),
            )
        expected_channels = preprocessing.get("channel_names")
        if not isinstance(expected_channels, (list, tuple)) or not expected_channels:
            return _failure(
                "inference_preprocessor_not_configured",
                "Checkpoint preprocessing.channel_names is required to verify channel order.",
                requested_window=requested_window,
                provenance=self.provenance(),
            )
        expected_rate = preprocessing.get("sample_rate_hz")
        if expected_rate is None or float(expected_rate) <= 0:
            return _failure(
                "inference_preprocessor_not_configured",
                "Checkpoint preprocessing.sample_rate_hz must be a positive number.",
                requested_window=requested_window,
                provenance=self.provenance(),
            )
        transform = self._resolve_signal_transform(preprocessing)
        if isinstance(transform, dict):
            return {
                **transform,
                "requested_window": requested_window,
                "provenance": self.provenance(),
            }
        transform_name, filter_config, reader_spec = transform
        self._active_window_reader = (
            reader_spec if isinstance(reader_spec, str) else "injected_callable"
        )
        self._active_signal_transform = transform_name
        expected_window_seconds = preprocessing.get("window_seconds")
        if expected_window_seconds is None:
            expected_window_seconds = _nested(self.config, "protocol").get("window_seconds")
        if (
            expected_window_seconds is not None
            and abs(
                float(requested_window["duration_seconds"])
                - float(expected_window_seconds)
            )
            > 1e-6
        ):
            return _failure(
                "inference_window_mismatch",
                (
                    f"Checkpoint/runtime protocol expects a {expected_window_seconds}s window, "
                    f"but {requested_window['duration_seconds']}s was requested."
                ),
                requested_window=requested_window,
                provenance=self.provenance(),
            )

        try:
            reader = (
                _import_callable(reader_spec)
                if isinstance(reader_spec, str)
                else reader_spec
            )
            window = _call_supported(
                reader,
                path=record.source_path,
                start_seconds=start_seconds,
                duration_seconds=end_seconds - start_seconds,
                filter_config=filter_config,
            )
            raw_data = getattr(window, "data", None)
            window_metadata = _to_python(getattr(window, "metadata", {}) or {})
            if raw_data is None:
                raise ValueError("EDF window reader returned no data")
        except Exception as exc:
            return _failure(
                "edf_window_read_failed",
                str(exc),
                requested_window=requested_window,
                provenance=self.provenance(),
            )

        try:
            import numpy as np
            import torch

            data = np.asarray(raw_data, dtype=np.float32)
            if data.ndim != 2:
                raise ValueError(f"Expected EDF window [C,T], got shape {data.shape}")
            observed_rate = window_metadata.get("sample_rate_hz") or window_metadata.get(
                "sampling_rate_hz"
            )
            if observed_rate is None:
                raise ValueError("EDF window reader did not report sample_rate_hz")
            if abs(float(expected_rate) - float(observed_rate)) > 1e-6:
                raise ValueError(
                    f"Checkpoint expects {expected_rate} Hz but EDF window is {observed_rate} Hz"
                )
            observed_channels = window_metadata.get("channel_names") or window_metadata.get(
                "channels"
            )
            if observed_channels is None:
                raise ValueError("EDF window reader did not report channel_names")
            if list(expected_channels) != list(observed_channels):
                raise ValueError("Checkpoint and EDF window channel order do not match")
            physical_unit = window_metadata.get("physical_unit") or window_metadata.get("unit")
            if not _is_microvolt_unit(physical_unit):
                raise ValueError(
                    f"Protocol-v1 expects physical microvolts, got {physical_unit!r}"
                )
            if transform_name == "bandpass":
                observed_preprocessing = window_metadata.get("preprocessing")
                if not isinstance(observed_preprocessing, Mapping):
                    raise ValueError(
                        "Filtered checkpoint requires preprocessing metadata from shared reader"
                    )
                for key in (
                    "low_hz",
                    "high_hz",
                    "order",
                    "zero_phase",
                    "context_seconds",
                    "edge_mode",
                ):
                    expected = getattr(filter_config, key)
                    observed = observed_preprocessing.get(key)
                    if observed is None or observed != expected:
                        raise ValueError(
                            f"Shared reader preprocessing mismatch for {key}: "
                            f"expected {expected!r}, got {observed!r}"
                        )
            center, scale = stats
            raw_tensor = torch.as_tensor(data, dtype=torch.float32, device=self.device).unsqueeze(0)
            center_tensor = torch.as_tensor(
                center, dtype=torch.float32, device=self.device
            ).flatten()
            scale_tensor = torch.as_tensor(
                scale, dtype=torch.float32, device=self.device
            ).flatten()
            if center_tensor.shape[0] != data.shape[0] or scale_tensor.shape[0] != data.shape[0]:
                raise ValueError(
                    "Normalization channel count does not match the EDF inference window"
                )
            if not np.isfinite(data).all() or not torch.isfinite(center_tensor).all():
                raise ValueError("EDF window or normalization center contains non-finite values")
            if not torch.isfinite(scale_tensor).all() or torch.any(scale_tensor <= 0):
                raise ValueError("Normalization scale must contain finite positive values")
            raw_tensor = (
                raw_tensor - center_tensor.view(1, -1, 1)
            ) / scale_tensor.view(1, -1, 1)
            eval_method = getattr(self._model, "eval", None)
            if callable(eval_method):
                eval_method()
            with torch.no_grad():
                model_output = self._model(raw_tensor)
        except Exception as exc:
            return _failure(
                "model_inference_failed",
                str(exc),
                requested_window=requested_window,
                channel_metadata=window_metadata,
                provenance=self.provenance(),
            )

        probability = _first_scalar(
            getattr(model_output, "probability", None)
            if not isinstance(model_output, Mapping)
            else model_output.get("probability")
        )
        if probability is None or not 0.0 <= probability <= 1.0:
            return _failure(
                "invalid_predictor_output",
                "Model did not return a finite preictal probability in [0,1].",
                requested_window=requested_window,
                channel_metadata=window_metadata,
                provenance=self.provenance(),
            )

        def output_field(name: str) -> Any:
            if isinstance(model_output, Mapping):
                return model_output.get(name)
            return getattr(model_output, name, None)

        expert_probabilities = _to_python(output_field("expert_probabilities")) or []
        while (
            isinstance(expert_probabilities, list)
            and len(expert_probabilities) == 1
            and isinstance(expert_probabilities[0], list)
        ):
            expert_probabilities = expert_probabilities[0]
        router_weights = _to_python(output_field("router_weights")) or []
        while (
            isinstance(router_weights, list)
            and len(router_weights) == 1
            and isinstance(router_weights[0], list)
        ):
            router_weights = router_weights[0]

        inference = _nested(self.config, "inference")
        decision = checkpoint.get("decision") or {}
        checkpoint_threshold = (
            decision.get("threshold")
            if isinstance(decision, Mapping)
            else None
        )
        if checkpoint_threshold is None:
            checkpoint_threshold = checkpoint.get("decision_threshold")
        if checkpoint_threshold is None:
            training = checkpoint.get("training") or {}
            fit_config = training.get("fit_config") if isinstance(training, Mapping) else {}
            if isinstance(fit_config, Mapping):
                checkpoint_threshold = fit_config.get("threshold")
        decision_threshold = float(
            threshold
            if threshold is not None
            else checkpoint_threshold
            if checkpoint_threshold is not None
            else inference.get("decision_threshold", 0.5)
        )
        prediction_label = "preictal" if probability >= decision_threshold else "interictal"
        threshold_source = (
            "tool_override"
            if threshold is not None
            else "checkpoint_decision"
            if checkpoint_threshold is not None
            else "runtime_config_default"
        )
        epsilon = 1e-12
        binary_entropy = -(
            probability * math.log(max(probability, epsilon), 2)
            + (1.0 - probability) * math.log(max(1.0 - probability, epsilon), 2)
        )
        numeric_experts = [
            float(value)
            for value in expert_probabilities
            if isinstance(value, (int, float)) and math.isfinite(float(value))
        ]
        disagreement = None
        if numeric_experts:
            mean = sum(numeric_experts) / len(numeric_experts)
            disagreement = math.sqrt(
                sum((value - mean) ** 2 for value in numeric_experts)
                / len(numeric_experts)
            )
        model_config = checkpoint.get("model_config") or {}
        expert_names = (
            model_config.get("expert_names")
            or model_config.get("experts")
            or _nested(self.config, "model").get("experts")
            or DEFAULT_EXPERT_NAMES
        )
        expert_outputs = {
            str(name): {"preictal_probability": float(value)}
            for name, value in zip(expert_names, numeric_experts)
        }
        return {
            "status": "ok",
            "available": True,
            "requested_window": requested_window,
            "prediction": {
                "label": prediction_label,
                "probability": probability,
                "probabilities": {
                    "interictal": 1.0 - probability,
                    "preictal": probability,
                },
                "decision_threshold": decision_threshold,
                "decision_threshold_source": threshold_source,
                "decision_policy": _to_python(decision),
                "interpretation_scope": "single_window_preictal_probability",
            },
            "expert_outputs": expert_outputs,
            "router_weights": router_weights,
            "uncertainty": {
                "binary_entropy_bits": binary_entropy,
                "distance_to_threshold": abs(probability - decision_threshold),
                "expert_probability_std": disagreement,
                "calibration": (
                    decision.get("calibration", "not_reported")
                    if isinstance(decision, Mapping)
                    else "not_reported"
                ),
            },
            "channel_metadata": window_metadata,
            "provenance": {
                **self.provenance(),
                "normalization": "checkpoint_train_only_channel_statistics",
                "signal_transform": transform_name,
                "model_config": _to_python(model_config),
                "decision": _to_python(decision),
            },
        }
