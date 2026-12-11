"""Leakage-aware chronological seizure-cluster splitting."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from math import ceil
from typing import Any


@dataclass(frozen=True)
class PredictionProtocol:
    sop_seconds: float = 1800.0
    sph_seconds: float = 300.0
    window_seconds: float = 30.0
    stride_seconds: float = 30.0
    interictal_guard_seconds: float = 7200.0
    postictal_guard_seconds: float = 7200.0
    cluster_gap_seconds: float = 7200.0

    @property
    def preictal_lookback_seconds(self) -> float:
        return self.sop_seconds + self.sph_seconds

    def validate(self) -> None:
        values = asdict(self)
        if any(float(value) <= 0 for value in values.values()):
            raise ValueError("All prediction protocol durations must be positive")
        if self.window_seconds > self.sop_seconds:
            raise ValueError("Window duration cannot exceed SOP")
        if self.stride_seconds > self.sop_seconds:
            raise ValueError("Window stride cannot exceed SOP")


def _records_by_patient(manifest: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in manifest["records"]:
        if not record.get("included") or record.get("timeline_start_seconds") is None:
            continue
        grouped.setdefault(record["patient_id"], []).append(record)
    for records in grouped.values():
        records.sort(key=lambda item: item["timeline_start_seconds"])
    return grouped


def _events_by_patient(manifest: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for seizure in manifest["seizures"]:
        grouped.setdefault(seizure["patient_id"], []).append(seizure)
    for seizures in grouped.values():
        seizures.sort(key=lambda item: item["onset_timeline_seconds"])
    return grouped


def _cluster_events(
    patient_id: str,
    events: list[dict[str, Any]],
    gap_seconds: float,
) -> list[dict[str, Any]]:
    clusters: list[list[dict[str, Any]]] = []
    for event in events:
        if (
            not clusters
            or event["onset_timeline_seconds"] - clusters[-1][-1]["end_timeline_seconds"]
            > gap_seconds
        ):
            clusters.append([event])
        else:
            clusters[-1].append(event)
    return [
        {
            "cluster_id": f"{patient_id}:cluster-{index:03d}",
            "patient_id": patient_id,
            "seizure_ids": [item["seizure_id"] for item in items],
            "lead_seizure_id": items[0]["seizure_id"],
            "start_timeline_seconds": items[0]["onset_timeline_seconds"],
            "end_timeline_seconds": max(item["end_timeline_seconds"] for item in items),
            "seizure_count": len(items),
            "split": None,
            "eligible_for_prediction": False,
            "preictal_exclusion_reasons": [],
        }
        for index, items in enumerate(clusters)
    ]


def _first_grid_start(interval_start: float, record_start: float, stride: float) -> float:
    if record_start <= interval_start:
        return interval_start
    return interval_start + ceil((record_start - interval_start) / stride) * stride


def _has_complete_window(
    records: list[dict[str, Any]],
    interval_start: float,
    interval_end: float,
    protocol: PredictionProtocol,
) -> bool:
    for record in records:
        start = _first_grid_start(
            interval_start, record["timeline_start_seconds"], protocol.stride_seconds
        )
        end = min(interval_end, record["timeline_end_seconds"])
        if start + protocol.window_seconds <= end + 1e-9:
            return True
    return False


def _assign_available_splits(clusters: list[dict[str, Any]]) -> tuple[bool, str]:
    eligible = [item for item in clusters if item["eligible_for_prediction"]]
    if len(eligible) >= 3:
        for cluster in eligible[:-2]:
            cluster["split"] = "train"
        eligible[-2]["split"] = "validation"
        eligible[-1]["split"] = "test"
        return True, "complete_train_validation_test"
    if len(eligible) == 2:
        eligible[0]["split"] = "train"
        eligible[1]["split"] = "test"
        return False, "incomplete_split_missing_validation"
    if len(eligible) == 1:
        eligible[0]["split"] = "train"
        return False, "incomplete_split_train_only"
    return False, "incomplete_split_no_eligible_clusters"


def _split_boundaries(clusters: list[dict[str, Any]]) -> list[dict[str, Any]]:
    assigned = [item for item in clusters if item["split"] is not None]
    boundaries: list[dict[str, Any]] = []
    for previous, current in zip(assigned, assigned[1:]):
        if previous["split"] == current["split"]:
            continue
        boundary = (
            previous["end_timeline_seconds"] + current["start_timeline_seconds"]
        ) / 2.0
        boundaries.append(
            {
                "at_timeline_seconds": boundary,
                "before_split": previous["split"],
                "after_split": current["split"],
                "previous_cluster_id": previous["cluster_id"],
                "next_cluster_id": current["cluster_id"],
            }
        )
    return boundaries


def assign_patient_splits(
    manifest: dict[str, Any],
    protocol: PredictionProtocol | None = None,
    *,
    in_place: bool = False,
) -> dict[str, Any]:
    """Assign final/penultimate eligible clusters to test/validation.

    Patients with fewer than three eligible clusters retain audit assignments,
    but are explicitly marked ineligible for model evaluation.
    """

    protocol = protocol or PredictionProtocol()
    protocol.validate()
    result = manifest if in_place else deepcopy(manifest)
    records_by_patient = _records_by_patient(result)
    events_by_patient = _events_by_patient(result)
    all_clusters: list[dict[str, Any]] = []
    patient_splits: list[dict[str, Any]] = []
    cluster_for_seizure: dict[str, dict[str, Any]] = {}

    for patient_id in sorted(set(records_by_patient) | set(events_by_patient)):
        records = records_by_patient.get(patient_id, [])
        events = events_by_patient.get(patient_id, [])
        clusters = _cluster_events(patient_id, events, protocol.cluster_gap_seconds)
        event_by_id = {item["seizure_id"]: item for item in events}
        prior_events: list[dict[str, Any]] = []
        for cluster in clusters:
            lead = event_by_id[cluster["lead_seizure_id"]]
            preictal_start = (
                lead["onset_timeline_seconds"] - protocol.preictal_lookback_seconds
            )
            preictal_end = lead["onset_timeline_seconds"] - protocol.sph_seconds
            reasons: list[str] = []
            if not lead["record_included"] or not lead.get("annotation_verified", False):
                reasons.append("lead_seizure_annotation_not_verified")
            if any(
                preictal_start < previous["end_timeline_seconds"]
                + protocol.postictal_guard_seconds
                for previous in prior_events
            ):
                reasons.append("preictal_overlaps_prior_postictal_guard")
            if not _has_complete_window(records, preictal_start, preictal_end, protocol):
                reasons.append("no_complete_preictal_window_in_included_record")
            cluster["preictal_start_timeline_seconds"] = preictal_start
            cluster["preictal_end_timeline_seconds"] = preictal_end
            cluster["preictal_exclusion_reasons"] = reasons
            cluster["eligible_for_prediction"] = not reasons
            prior_events.extend(
                event_by_id[seizure_id] for seizure_id in cluster["seizure_ids"]
            )
        evaluation_eligible, status = _assign_available_splits(clusters)
        boundaries = _split_boundaries(clusters)
        patient_splits.append(
            {
                "patient_id": patient_id,
                "evaluation_eligible": evaluation_eligible,
                "status": status,
                "seizure_count": len(events),
                "cluster_count": len(clusters),
                "eligible_cluster_count": sum(
                    item["eligible_for_prediction"] for item in clusters
                ),
                "split_cluster_counts": {
                    split: sum(item["split"] == split for item in clusters)
                    for split in ("train", "validation", "test")
                },
                "split_boundaries": boundaries,
            }
        )
        for cluster in clusters:
            all_clusters.append(cluster)
            for seizure_id in cluster["seizure_ids"]:
                cluster_for_seizure[seizure_id] = cluster

    for event in result["seizures"]:
        cluster = cluster_for_seizure.get(event["seizure_id"])
        event["cluster_id"] = None if cluster is None else cluster["cluster_id"]
        event["split"] = None if cluster is None else cluster["split"]
        event["is_lead_seizure"] = bool(
            cluster and cluster["lead_seizure_id"] == event["seizure_id"]
        )
    for record in result["records"]:
        for seizure in record.get("annotation", {}).get("seizures", ()):
            cluster = cluster_for_seizure.get(seizure.get("seizure_id"))
            seizure["cluster_id"] = None if cluster is None else cluster["cluster_id"]
            seizure["split"] = None if cluster is None else cluster["split"]

    result["prediction_protocol"] = {
        **asdict(protocol),
        "preictal_definition": "[onset-(SOP+SPH), onset-SPH)",
        "cluster_definition": "onset_i - end_(i-1) <= cluster_gap_seconds",
        "split_policy": {
            "three_or_more": "all_but_last_two=train, penultimate=validation, final=test",
            "two": "first=train, final=test, evaluation_eligible=false",
            "one": "train_only, evaluation_eligible=false",
            "training_cli_default": "skip_evaluation_ineligible_patients",
            "checkpoint_selection": "validation_only_never_test",
        },
        "normalization_fit_split": "train_only",
    }
    result["seizure_clusters"] = all_clusters
    result["patient_splits"] = patient_splits
    result["statistics"]["seizure_cluster_count"] = len(all_clusters)
    result["statistics"]["evaluation_eligible_patient_count"] = sum(
        item["evaluation_eligible"] for item in patient_splits
    )
    return result
