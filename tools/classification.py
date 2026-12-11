"""Seizure-type classification interface placeholder."""

from __future__ import annotations

from agent.context import EEGSessionContext

from .common import interface_only_result


def classify_seizure_type(
    context: EEGSessionContext,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
) -> dict:
    return interface_only_result(
        "classifySeizureType",
        "Seizure-type classification",
        context=context,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
    )
