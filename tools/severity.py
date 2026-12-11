"""ESS interface placeholder; the scale is intentionally undefined for now."""

from __future__ import annotations

from agent.context import EEGSessionContext

from .common import interface_only_result


def estimate_seizure_severity(
    context: EEGSessionContext,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
) -> dict:
    result = interface_only_result(
        "estimateSeizureSeverity",
        "ESS seizure-severity estimation",
        context=context,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
    )
    result["ess_definition"] = None
    result["label_source"] = None
    return result
