"""Checkpoint-backed preictal/interictal prediction tool."""

from __future__ import annotations

import math
from typing import Any

from agent.context import EEGSessionContext
from epilepsy.runtime.predictor import CheckpointPredictor

from .common import NON_DIAGNOSTIC_DISCLAIMER, record_reference, unavailable_result


def predict_seizure(
    context: EEGSessionContext,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
    threshold: float | None = None,
) -> dict[str, Any]:
    inference_config = dict(context.config.get("inference") or {})
    if start_seconds is None:
        start_seconds = inference_config.get("default_start_seconds")
    if end_seconds is None:
        end_seconds = inference_config.get("default_end_seconds")
    if threshold is None:
        threshold = inference_config.get("decision_threshold")
    if context.record is None:
        return unavailable_result(
            "predictSeizure",
            "record_not_registered",
            "Register an EDF record before requesting seizure prediction.",
            context=context,
        )
    if start_seconds is not None and end_seconds is not None and end_seconds <= start_seconds:
        return unavailable_result(
            "predictSeizure",
            "invalid_window",
            "end_seconds must be greater than start_seconds.",
            context=context,
        )
    if context.record.duration_seconds is not None:
        if start_seconds is not None and start_seconds >= context.record.duration_seconds:
            return unavailable_result(
                "predictSeizure",
                "window_out_of_bounds",
                "start_seconds is outside the registered recording.",
                context=context,
            )
        if end_seconds is not None and end_seconds > context.record.duration_seconds:
            return unavailable_result(
                "predictSeizure",
                "window_out_of_bounds",
                "end_seconds is outside the registered recording.",
                context=context,
            )

    predictor = context.predictor
    if predictor is None:
        predictor = CheckpointPredictor.from_config(context.config)
        context.set_predictor(predictor)

    try:
        output = predictor.predict_record(
            context.record,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
            threshold=threshold,
        )
    except Exception as exc:  # fail closed at the clinical tool boundary
        return unavailable_result(
            "predictSeizure",
            "prediction_runtime_error",
            str(exc),
            context=context,
            provenance=getattr(predictor, "provenance", lambda: {})(),
        )

    output = dict(output or {})
    if output.get("status") != "ok" or not output.get("available"):
        reason = output.get("failure_reason") or {}
        return unavailable_result(
            "predictSeizure",
            str(reason.get("code") or "prediction_unavailable"),
            str(reason.get("message") or "The configured predictor returned no result."),
            context=context,
            provenance=output.get("provenance") or predictor.provenance(),
            requested_window=output.get("requested_window")
            or {"start_seconds": start_seconds, "end_seconds": end_seconds},
            channel_metadata=output.get("channel_metadata") or {},
            uncertainty=output.get("uncertainty") or {},
        )

    prediction = dict(output.get("prediction") or {})
    try:
        probability = float(prediction.get("probability"))
    except (TypeError, ValueError):
        probability = math.nan
    label = prediction.get("label")
    if (
        not prediction
        or not math.isfinite(probability)
        or not 0.0 <= probability <= 1.0
        or label not in {"preictal", "interictal"}
    ):
        return unavailable_result(
            "predictSeizure",
            "invalid_predictor_output",
            "Predictor output did not include a finite preictal probability in [0,1].",
            context=context,
            provenance=output.get("provenance") or predictor.provenance(),
        )
    prediction["probability"] = probability

    return {
        "tool": "predictSeizure",
        "status": "ok",
        "available": True,
        "capability_status": "checkpoint_inference",
        "non_diagnostic": True,
        "clinical_use": False,
        "record": record_reference(context),
        "requested_window": output.get("requested_window")
        or {"start_seconds": start_seconds, "end_seconds": end_seconds},
        "prediction": prediction,
        "expert_outputs": output.get("expert_outputs") or {},
        "router_weights": output.get("router_weights") or [],
        "uncertainty": output.get("uncertainty") or {},
        "channel_metadata": output.get("channel_metadata") or {},
        "provenance": output.get("provenance") or predictor.provenance(),
        "disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
    }
