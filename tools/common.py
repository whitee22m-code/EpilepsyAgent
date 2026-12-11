"""Shared tool response helpers."""

from __future__ import annotations

from typing import Any

from agent.context import EEGSessionContext


NON_DIAGNOSTIC_DISCLAIMER = (
    "Research-use EEG output only. It is not a diagnosis, treatment recommendation, "
    "or substitute for review by a qualified clinician."
)


def record_reference(context: EEGSessionContext) -> dict[str, Any] | None:
    if context.record is None:
        return None
    record = context.record
    return {
        "record_id": record.record_id,
        "source_path": record.source_path,
        "sampling_rate_hz": record.sampling_rate_hz,
        "channel_names": list(record.channel_names),
        "n_channels": len(record.channel_names),
        "duration_seconds": record.duration_seconds,
    }


def unavailable_result(
    tool_name: str,
    code: str,
    message: str,
    *,
    context: EEGSessionContext,
    status: str = "unavailable",
    capability_status: str = "runtime_unavailable",
    **extra: Any,
) -> dict[str, Any]:
    return {
        "tool": tool_name,
        "status": status,
        "available": False,
        "capability_status": capability_status,
        "non_diagnostic": True,
        "clinical_use": False,
        "record": record_reference(context),
        "failure_reason": {"code": code, "message": message},
        "disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
        **extra,
    }


def interface_only_result(
    tool_name: str,
    capability: str,
    *,
    context: EEGSessionContext,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
) -> dict[str, Any]:
    return unavailable_result(
        tool_name,
        "not_implemented",
        (
            f"{capability} is an interface-only placeholder. No validated model or "
            "label definition is connected, so no result was generated."
        ),
        context=context,
        status="not_implemented",
        capability_status="interface_only",
        requested_window={
            "start_seconds": start_seconds,
            "end_seconds": end_seconds,
        },
        result=None,
    )
