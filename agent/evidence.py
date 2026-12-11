"""Small, machine-readable evidence records for tool observations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from .context import EEGSessionContext, utc_now


@dataclass(frozen=True)
class EvidenceRecord:
    id: str
    session_id: str
    timestamp: str
    tool: str
    status: str
    claim: str
    non_diagnostic: bool
    record_id: str | None
    time_window: Mapping[str, float | None]
    provenance: Mapping[str, Any]
    values: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _claim_for_result(tool_name: str, result: Mapping[str, Any]) -> str:
    status = str(result.get("status") or "unknown")
    if status == "ok" and tool_name == "predictSeizure":
        prediction = result.get("prediction") or {}
        label = prediction.get("label") or prediction.get("prediction") or "unspecified"
        probability = prediction.get("probability")
        if probability is None:
            return f"The configured seizure predictor returned label {label}."
        return (
            "The configured seizure predictor returned label "
            f"{label} with probability {float(probability):.6f}."
        )
    if status == "not_implemented":
        return f"{tool_name} is interface-only and returned no clinical result."
    reason = result.get("failure_reason") or {}
    code = reason.get("code") if isinstance(reason, Mapping) else None
    return f"{tool_name} returned no result ({code or status})."


def build_tool_evidence(
    context: EEGSessionContext,
    tool_name: str,
    arguments: Mapping[str, Any],
    result: Mapping[str, Any],
) -> EvidenceRecord:
    record = context.record
    provenance = dict(result.get("provenance") or {})
    data_source = result.get("data_source")
    if data_source:
        provenance["data_source"] = data_source
    return EvidenceRecord(
        id=context.next_evidence_id(tool_name),
        session_id=context.session_id,
        timestamp=utc_now(),
        tool=tool_name,
        status=str(result.get("status") or "unknown"),
        claim=_claim_for_result(tool_name, result),
        non_diagnostic=bool(result.get("non_diagnostic", True)),
        record_id=record.record_id if record else None,
        time_window={
            "start_seconds": arguments.get("start_seconds"),
            "end_seconds": arguments.get("end_seconds"),
        },
        provenance=provenance,
        values=dict(result),
    )
