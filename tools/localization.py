"""Epileptogenic-zone localization interface placeholder."""

from __future__ import annotations

from agent.context import EEGSessionContext

from .common import interface_only_result


def localize_epileptogenic_zone(
    context: EEGSessionContext,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
) -> dict:
    return interface_only_result(
        "localizeEpileptogenicZone",
        "Epileptogenic-zone localization",
        context=context,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
    )
