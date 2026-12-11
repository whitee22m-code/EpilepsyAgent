"""Build the explicit epilepsy-only tool profile."""

from __future__ import annotations

from .classification import classify_seizure_type
from .localization import localize_epileptogenic_zone
from .registry import FunctionRegistry, ToolDefinition
from .seizure_prediction import predict_seizure
from .severity import estimate_seizure_severity


EPILEPSY_TOOL_NAMES = (
    "predictSeizure",
    "localizeEpileptogenicZone",
    "classifySeizureType",
    "estimateSeizureSeverity",
)


WINDOW_PROPERTIES = {
    "start_seconds": {
        "type": "number",
        "minimum": 0,
        "description": "Optional inclusive start time in seconds within the registered EDF.",
    },
    "end_seconds": {
        "type": "number",
        "minimum": 0,
        "description": "Optional exclusive end time in seconds within the registered EDF.",
    },
}


def _window_schema(*, include_threshold: bool = False) -> dict:
    properties = dict(WINDOW_PROPERTIES)
    if include_threshold:
        properties["threshold"] = {
            "type": "number",
            "minimum": 0,
            "maximum": 1,
            "description": "Optional preictal decision threshold; checkpoint default otherwise.",
        }
    return {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }


def build_epilepsy_registry() -> FunctionRegistry:
    registry = FunctionRegistry()
    registry.add(
        ToolDefinition(
            name="predictSeizure",
            description=(
                "Run the configured checkpoint predictor for preictal versus interictal "
                "research inference on the registered EDF. Returns unavailable when the "
                "checkpoint or inference preprocessing is not configured."
            ),
            # The LLM may choose a time window, but cannot alter the validated
            # checkpoint decision threshold. CLI/config overrides remain explicit.
            parameters=_window_schema(),
            handler=predict_seizure,
        )
    )
    registry.add(
        ToolDefinition(
            name="localizeEpileptogenicZone",
            description=(
                "Interface-only placeholder for non-diagnostic epileptogenic-zone "
                "localization. It currently returns not_implemented and no location."
            ),
            parameters=_window_schema(),
            handler=localize_epileptogenic_zone,
        )
    )
    registry.add(
        ToolDefinition(
            name="classifySeizureType",
            description=(
                "Interface-only placeholder for seizure-type classification. It currently "
                "returns not_implemented and no seizure class."
            ),
            parameters=_window_schema(),
            handler=classify_seizure_type,
        )
    )
    registry.add(
        ToolDefinition(
            name="estimateSeizureSeverity",
            description=(
                "Interface-only ESS placeholder. The ESS definition and labels are not yet "
                "specified, so it returns not_implemented and no severity score."
            ),
            parameters=_window_schema(),
            handler=estimate_seizure_severity,
        )
    )
    return registry
