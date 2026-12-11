"""Generate leakage-safe preictal/interictal CHB-MIT window references."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from math import ceil
from pathlib import Path
from typing import Any, Iterable, Mapping

from .channels import STANDARD_18_BIPOLAR_CHANNELS
from .preprocessing import DEFAULT_BANDPASS_CONFIG
from .splits import PredictionProtocol, assign_patient_splits


WINDOW_INDEX_SCHEMA_VERSION = "chbmit-window-index-v2"
LOSO_WINDOW_INDEX_SCHEMA_VERSION = "chbmit-loso-window-index-v1"
REQUIRED_EVALUATION_SPLITS = ("train", "validation", "test")
REQUIRED_BINARY_LABELS = (0, 1)


@dataclass(frozen=True)
class WindowReference:
    window_id: str
    patient_id: str
    case_id: str
    subject_id: str
    record_id: str
    relative_path: str
    split: str
    label: int
    label_name: str
    start_seconds: float
    end_seconds: float
    timeline_start_seconds: float
    timeline_end_seconds: float
    start_sample: int
    end_sample: int
    sample_rate_hz: float
    cluster_id: str
    seizure_id: str
    seizure_onset_seconds: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "WindowReference":
        payload = dict(value)
        payload.setdefault("subject_id", payload["patient_id"])
        return cls(**{key: payload[key] for key in cls.__dataclass_fields__})


def _patient_statistics(
    manifest: Mapping[str, Any], windows: Iterable[WindowReference]
) -> dict[str, dict[str, Any]]:
    """Build a lossless patient inventory alongside accepted model windows."""

    patient_ids = {
        str(item["patient_id"])
        for collection in (manifest.get("records", []), manifest.get("seizures", []))
        for item in collection
    }
    patient_ids.update(
        str(item["patient_id"]) for item in manifest.get("seizure_clusters", [])
    )
    split_names = ("train", "validation", "test", "corpus")
    result = {
        patient_id: {
            "seizure_count": 0,
            "cluster_count": 0,
            "eligible_prediction_event_count": 0,
            "interictal_windows": 0,
            "preictal_windows": 0,
            "window_count": 0,
            "split_label_counts": {
                split: {"interictal": 0, "preictal": 0, "total": 0}
                for split in split_names
            },
        }
        for patient_id in sorted(patient_ids)
    }
    for seizure in manifest.get("seizures", []):
        result[str(seizure["patient_id"])]["seizure_count"] += 1
    for cluster in manifest.get("seizure_clusters", []):
        row = result[str(cluster["patient_id"])]
        row["cluster_count"] += 1
        row["eligible_prediction_event_count"] += int(
            bool(cluster.get("eligible_for_prediction"))
        )
    for window in windows:
        row = result[window.patient_id]
        row[f"{window.label_name}_windows"] += 1
        row["window_count"] += 1
        split_counts = row["split_label_counts"].setdefault(
            window.split, {"interictal": 0, "preictal": 0, "total": 0}
        )
        split_counts[window.label_name] += 1
        split_counts["total"] += 1
    return result


def audit_patient_split_class_coverage(
    windows: Iterable[WindowReference],
) -> dict[str, dict[str, Any]]:
    """Report whether every patient split contains both binary labels.

    A chronological seizure-cluster assignment alone is insufficient for a
    trainable patient-specific fold: long guard intervals and recording gaps can
    leave a split with preictal windows only.  Those folds must be rejected
    before checkpoint selection rather than producing undefined metrics.
    """

    labels_by_patient: dict[str, dict[str, set[int]]] = {}
    counts_by_patient: dict[str, dict[str, dict[str, int]]] = {}
    for window in windows:
        labels_by_patient.setdefault(
            window.patient_id,
            {split: set() for split in REQUIRED_EVALUATION_SPLITS},
        )[window.split].add(int(window.label))
        split_counts = counts_by_patient.setdefault(
            window.patient_id,
            {
                split: {"interictal": 0, "preictal": 0, "total": 0}
                for split in REQUIRED_EVALUATION_SPLITS
            },
        )[window.split]
        split_counts[window.label_name] += 1
        split_counts["total"] += 1

    required = set(REQUIRED_BINARY_LABELS)
    audit: dict[str, dict[str, Any]] = {}
    for patient_id in sorted(labels_by_patient):
        missing_by_split = {
            split: [
                "preictal" if label else "interictal"
                for label in REQUIRED_BINARY_LABELS
                if label not in labels_by_patient[patient_id][split]
            ]
            for split in REQUIRED_EVALUATION_SPLITS
        }
        eligible = all(
            labels_by_patient[patient_id][split] == required
            for split in REQUIRED_EVALUATION_SPLITS
        )
        audit[patient_id] = {
            "eligible": eligible,
            "reason": None if eligible else "missing_binary_class_in_split",
            "missing_labels_by_split": missing_by_split,
            "split_label_counts": counts_by_patient[patient_id],
        }
    return audit


def annotate_manifest_training_eligibility(
    manifest: dict[str, Any],
    window_index: dict[str, Any],
    *,
    in_place: bool = False,
) -> dict[str, Any]:
    """Attach post-window class coverage and final training eligibility."""

    result = manifest if in_place else deepcopy(manifest)
    audit = dict(
        (window_index.get("statistics") or {}).get("patient_class_coverage") or {}
    )
    eligible_count = 0
    for patient in result.get("patient_splits", []):
        coverage = audit.get(patient["patient_id"])
        patient["window_class_coverage"] = coverage
        patient["training_eligible"] = bool(
            patient.get("evaluation_eligible")
            and coverage
            and coverage.get("eligible")
        )
        eligible_count += int(patient["training_eligible"])
    result.setdefault("statistics", {})[
        "training_eligible_patient_count"
    ] = eligible_count
    result["training_eligibility_policy"] = dict(
        window_index.get("eligibility_policy") or {}
    )
    return result


def _overlaps(start: float, end: float, intervals: Iterable[tuple[float, float]]) -> bool:
    return any(start < right and end > left for left, right in intervals)


def _first_grid_start(origin: float, lower_bound: float, stride: float) -> float:
    if origin >= lower_bound:
        return origin
    return origin + ceil((lower_bound - origin) / stride - 1e-12) * stride


def _iter_record_windows(
    record: dict[str, Any],
    interval_start: float,
    interval_end: float,
    protocol: PredictionProtocol,
    *,
    grid_origin: float,
) -> Iterable[tuple[float, float]]:
    record_start = float(record["timeline_start_seconds"])
    record_end = float(record["timeline_end_seconds"])
    start = _first_grid_start(
        grid_origin, max(interval_start, record_start), protocol.stride_seconds
    )
    upper = min(interval_end, record_end)
    while start + protocol.window_seconds <= upper + 1e-9:
        yield start, start + protocol.window_seconds
        start += protocol.stride_seconds


def _patient_split_intervals(
    patient: dict[str, Any],
    coverage_start: float,
    coverage_end: float,
) -> dict[str, list[tuple[float, float]]]:
    intervals = {"train": [], "validation": [], "test": []}
    boundaries = sorted(
        patient["split_boundaries"], key=lambda item: item["at_timeline_seconds"]
    )
    if not boundaries:
        split_counts = patient["split_cluster_counts"]
        available = [name for name, count in split_counts.items() if count]
        if len(available) == 1:
            intervals[available[0]].append((coverage_start, coverage_end))
        return intervals
    cursor = coverage_start
    active_split = boundaries[0]["before_split"]
    for boundary in boundaries:
        point = min(max(float(boundary["at_timeline_seconds"]), cursor), coverage_end)
        if point > cursor:
            intervals[active_split].append((cursor, point))
        cursor = point
        active_split = boundary["after_split"]
    if cursor < coverage_end:
        intervals[active_split].append((cursor, coverage_end))
    return intervals


def _window_reference(
    record: dict[str, Any],
    split: str,
    label: int,
    timeline_start: float,
    timeline_end: float,
    cluster_id: str,
    seizure_id: str,
    seizure_onset: float | None,
) -> WindowReference:
    record_start = float(record["timeline_start_seconds"])
    start_seconds = timeline_start - record_start
    end_seconds = timeline_end - record_start
    sample_rate = float(record["sample_rate_hz"])
    start_sample = round(start_seconds * sample_rate)
    end_sample = round(end_seconds * sample_rate)
    window_id = f"{record['record_id']}:{start_sample:010d}:{'pre' if label else 'int'}"
    return WindowReference(
        window_id=window_id,
        patient_id=record["patient_id"],
        case_id=record["case_id"],
        subject_id=record.get("subject_id", record["patient_id"]),
        record_id=record["record_id"],
        relative_path=record["relative_path"],
        split=split,
        label=label,
        label_name="preictal" if label else "interictal",
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        timeline_start_seconds=timeline_start,
        timeline_end_seconds=timeline_end,
        start_sample=start_sample,
        end_sample=end_sample,
        sample_rate_hz=sample_rate,
        cluster_id=cluster_id,
        seizure_id=seizure_id,
        seizure_onset_seconds=seizure_onset,
    )


def build_window_index(
    manifest: dict[str, Any],
    protocol: PredictionProtocol | None = None,
    *,
    evaluation_eligible_only: bool = True,
    require_complete_class_coverage: bool = True,
) -> dict[str, Any]:
    """Create references only; EEG samples remain on disk until dataset access."""

    protocol = protocol or PredictionProtocol()
    protocol.validate()
    if "seizure_clusters" not in manifest or "patient_splits" not in manifest:
        manifest = assign_patient_splits(manifest, protocol)
    records_by_patient: dict[str, list[dict[str, Any]]] = {}
    for record in manifest["records"]:
        if record.get("included") and record.get("timeline_start_seconds") is not None:
            records_by_patient.setdefault(record["patient_id"], []).append(record)
    for records in records_by_patient.values():
        records.sort(key=lambda item: item["timeline_start_seconds"])

    events_by_patient: dict[str, list[dict[str, Any]]] = {}
    for event in manifest["seizures"]:
        events_by_patient.setdefault(event["patient_id"], []).append(event)
    patient_status = {item["patient_id"]: item for item in manifest["patient_splits"]}
    windows: dict[str, WindowReference] = {}
    skips: dict[str, int] = {}

    def skip(reason: str, count: int = 1) -> None:
        skips[reason] = skips.get(reason, 0) + count

    for patient_id, records in sorted(records_by_patient.items()):
        patient = patient_status.get(patient_id)
        if patient is None:
            skip("patient_has_no_split_metadata")
            continue
        if evaluation_eligible_only and not patient["evaluation_eligible"]:
            skip("evaluation_ineligible_patient", len(records))
            continue
        coverage_start = min(float(item["timeline_start_seconds"]) for item in records)
        coverage_end = max(float(item["timeline_end_seconds"]) for item in records)
        split_intervals = _patient_split_intervals(patient, coverage_start, coverage_end)
        events = events_by_patient.get(patient_id, [])
        guard_intervals = [
            (
                float(event["onset_timeline_seconds"])
                - protocol.interictal_guard_seconds,
                float(event["end_timeline_seconds"])
                + protocol.postictal_guard_seconds,
            )
            for event in events
        ]

        for cluster in (
            item
            for item in manifest["seizure_clusters"]
            if item["patient_id"] == patient_id
        ):
            if not cluster["eligible_for_prediction"] or cluster["split"] is None:
                skip("ineligible_preictal_cluster")
                continue
            split = cluster["split"]
            split_regions = split_intervals[split]
            interval_start = float(cluster["preictal_start_timeline_seconds"])
            interval_end = float(cluster["preictal_end_timeline_seconds"])
            for record in records:
                for start, end in _iter_record_windows(
                    record,
                    interval_start,
                    interval_end,
                    protocol,
                    grid_origin=interval_start,
                ):
                    if not any(
                        start >= left - 1e-9 and end <= right + 1e-9
                        for left, right in split_regions
                    ):
                        skip("preictal_window_crosses_split_boundary")
                        continue
                    reference = _window_reference(
                        record,
                        split,
                        1,
                        start,
                        end,
                        cluster["cluster_id"],
                        cluster["lead_seizure_id"],
                        float(cluster["start_timeline_seconds"]),
                    )
                    existing = windows.get(reference.window_id)
                    if existing is not None and existing.cluster_id != reference.cluster_id:
                        raise ValueError(
                            "One preictal window belongs to different seizure clusters; "
                            "increase cluster_gap_seconds"
                        )
                    windows[reference.window_id] = reference

        for split, regions in split_intervals.items():
            for region_start, region_end in regions:
                for record in records:
                    for start, end in _iter_record_windows(
                        record,
                        region_start,
                        region_end,
                        protocol,
                        grid_origin=float(record["timeline_start_seconds"]),
                    ):
                        if _overlaps(start, end, guard_intervals):
                            continue
                        reference = _window_reference(
                            record,
                            split,
                            0,
                            start,
                            end,
                            f"{patient_id}:background:{split}",
                            "",
                            None,
                        )
                        if reference.window_id in windows:
                            raise ValueError("Interictal and preictal windows overlap")
                        windows[reference.window_id] = reference

    ordered_before_class_audit = sorted(
        windows.values(),
        key=lambda item: (
            item.patient_id,
            item.timeline_start_seconds,
            item.label,
            item.window_id,
        ),
    )
    class_coverage_audit = audit_patient_split_class_coverage(
        ordered_before_class_audit
    )
    excluded_patients = {
        patient_id
        for patient_id, audit in class_coverage_audit.items()
        if not audit["eligible"]
    }
    ordered = (
        [
            item
            for item in ordered_before_class_audit
            if item.patient_id not in excluded_patients
        ]
        if require_complete_class_coverage
        else ordered_before_class_audit
    )
    if require_complete_class_coverage and excluded_patients:
        skips["patient_failed_split_class_coverage"] = len(excluded_patients)
        skips["windows_removed_for_split_class_coverage"] = (
            len(ordered_before_class_audit) - len(ordered)
        )
    counts: dict[str, dict[str, int]] = {
        split: {"interictal": 0, "preictal": 0, "total": 0}
        for split in ("train", "validation", "test")
    }
    patient_counts: dict[str, dict[str, int]] = {}
    for item in ordered:
        counts[item.split][item.label_name] += 1
        counts[item.split]["total"] += 1
        key = f"{item.split}_{item.label_name}"
        patient_counts.setdefault(item.patient_id, {})[key] = (
            patient_counts.setdefault(item.patient_id, {}).get(key, 0) + 1
        )
    return {
        "schema_version": WINDOW_INDEX_SCHEMA_VERSION,
        "manifest_schema_version": manifest["schema_version"],
        "protocol": asdict(protocol),
        "evaluation_eligible_only": evaluation_eligible_only,
        "require_complete_class_coverage": require_complete_class_coverage,
        "eligibility_policy": {
            "cluster_requirement": "at_least_three_eligible_chronological_clusters",
            "class_requirement": "both_interictal_and_preictal_in_every_split",
            "required_splits": list(REQUIRED_EVALUATION_SPLITS),
        },
        "channel_names": list(STANDARD_18_BIPOLAR_CHANNELS),
        "preprocessing": {
            "edf_calibration": "digital_to_native_physical_unit",
            "bandpass": asdict(DEFAULT_BANDPASS_CONFIG),
            "notch": None,
            "normalization": "none_in_dataset_train_fitted_checkpoint_normalizer_required",
        },
        "statistics": {
            "window_count": len(ordered),
            "split_label_counts": counts,
            "patient_counts": patient_counts,
            "patient_statistics": _patient_statistics(manifest, ordered),
            "patient_class_coverage": class_coverage_audit,
            "class_coverage_eligible_patient_count": sum(
                audit["eligible"] for audit in class_coverage_audit.values()
            ),
            "class_coverage_excluded_patient_count": len(excluded_patients)
            if require_complete_class_coverage
            else 0,
            "skipped": skips,
        },
        "windows": [item.to_dict() for item in ordered],
    }


def build_loso_window_index(
    manifest: dict[str, Any],
    protocol: PredictionProtocol | None = None,
) -> dict[str, Any]:
    """Build a split-neutral prediction corpus for subject-level LOSO.

    Unlike the patient-specific index, this includes every subject with an
    eligible prediction cluster and does not divide a subject's timeline.  A
    separate fold manifest assigns complete subjects to train/validation/test.
    """

    protocol = protocol or PredictionProtocol()
    protocol.validate()
    # Cluster eligibility depends on postictal guard and cluster-gap values.
    # Always rebuild derived cluster metadata so a manifest created under an
    # older protocol cannot silently control a new LOSO index.
    manifest = assign_patient_splits(manifest, protocol)

    records_by_patient: dict[str, list[dict[str, Any]]] = {}
    for record in manifest["records"]:
        if record.get("included") and record.get("timeline_start_seconds") is not None:
            records_by_patient.setdefault(record["patient_id"], []).append(record)
    for records in records_by_patient.values():
        records.sort(key=lambda item: item["timeline_start_seconds"])

    events_by_patient: dict[str, list[dict[str, Any]]] = {}
    for event in manifest["seizures"]:
        events_by_patient.setdefault(event["patient_id"], []).append(event)

    clusters_by_patient: dict[str, list[dict[str, Any]]] = {}
    for cluster in manifest["seizure_clusters"]:
        clusters_by_patient.setdefault(cluster["patient_id"], []).append(cluster)

    windows: dict[str, WindowReference] = {}
    skips: dict[str, int] = {}

    def skip(reason: str, count: int = 1) -> None:
        skips[reason] = skips.get(reason, 0) + count

    for patient_id, records in sorted(records_by_patient.items()):
        events = events_by_patient.get(patient_id, [])
        guard_intervals = [
            (
                float(event["onset_timeline_seconds"])
                - protocol.interictal_guard_seconds,
                float(event["end_timeline_seconds"])
                + protocol.postictal_guard_seconds,
            )
            for event in events
        ]

        for cluster in clusters_by_patient.get(patient_id, []):
            if not cluster.get("eligible_for_prediction"):
                skip("ineligible_preictal_cluster")
                continue
            interval_start = float(cluster["preictal_start_timeline_seconds"])
            interval_end = float(cluster["preictal_end_timeline_seconds"])
            for record in records:
                for start, end in _iter_record_windows(
                    record,
                    interval_start,
                    interval_end,
                    protocol,
                    grid_origin=interval_start,
                ):
                    reference = _window_reference(
                        record,
                        "corpus",
                        1,
                        start,
                        end,
                        cluster["cluster_id"],
                        cluster["lead_seizure_id"],
                        float(cluster["start_timeline_seconds"]),
                    )
                    existing = windows.get(reference.window_id)
                    if existing is not None and existing.cluster_id != reference.cluster_id:
                        raise ValueError(
                            "One preictal window belongs to different seizure clusters; "
                            "increase cluster_gap_seconds"
                        )
                    windows[reference.window_id] = reference

        for record in records:
            record_start = float(record["timeline_start_seconds"])
            record_end = float(record["timeline_end_seconds"])
            for start, end in _iter_record_windows(
                record,
                record_start,
                record_end,
                protocol,
                grid_origin=record_start,
            ):
                if _overlaps(start, end, guard_intervals):
                    continue
                reference = _window_reference(
                    record,
                    "corpus",
                    0,
                    start,
                    end,
                    f"{patient_id}:background",
                    "",
                    None,
                )
                if reference.window_id in windows:
                    raise ValueError("Interictal and preictal LOSO windows overlap")
                windows[reference.window_id] = reference

    ordered = sorted(
        windows.values(),
        key=lambda item: (
            item.patient_id,
            item.timeline_start_seconds,
            item.label,
            item.window_id,
        ),
    )
    subject_counts: dict[str, dict[str, int]] = {}
    for item in ordered:
        counts = subject_counts.setdefault(
            item.patient_id, {"interictal": 0, "preictal": 0, "total": 0}
        )
        counts[item.label_name] += 1
        counts["total"] += 1
    subjects_without_windows = sorted(set(records_by_patient) - set(subject_counts))
    if subjects_without_windows:
        raise ValueError(
            "strict LOSO requires at least one valid window for every subject; "
            "subjects without windows: " + ", ".join(subjects_without_windows)
        )
    subject_label_coverage = {
        patient_id: {
            "both_labels": bool(counts["interictal"] and counts["preictal"]),
            "missing_labels": [
                label
                for label, name in ((0, "interictal"), (1, "preictal"))
                if not counts[name]
            ],
        }
        for patient_id, counts in sorted(subject_counts.items())
    }

    return {
        "schema_version": LOSO_WINDOW_INDEX_SCHEMA_VERSION,
        "manifest_schema_version": manifest["schema_version"],
        "protocol": asdict(protocol),
        "split_policy": "split_neutral_complete_subject_corpus",
        "channel_names": list(STANDARD_18_BIPOLAR_CHANNELS),
        "preprocessing": {
            "edf_calibration": "digital_to_native_physical_unit",
            "bandpass": asdict(DEFAULT_BANDPASS_CONFIG),
            "notch": None,
            "normalization": "fit_on_each_fold_training_subjects_only",
        },
        "statistics": {
            "window_count": len(ordered),
            "subject_count": len(subject_counts),
            "case_count": len({item.case_id for item in ordered}),
            "subject_label_counts": subject_counts,
            "subject_label_coverage": subject_label_coverage,
            "patient_statistics": _patient_statistics(manifest, ordered),
            "skipped": skips,
        },
        "windows": [item.to_dict() for item in ordered],
    }


def save_window_index(index: dict[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return destination


def load_window_index(path: str | Path) -> dict[str, Any]:
    index = json.loads(Path(path).read_text(encoding="utf-8"))
    if index.get("schema_version") not in {
        WINDOW_INDEX_SCHEMA_VERSION,
        LOSO_WINDOW_INDEX_SCHEMA_VERSION,
    }:
        raise ValueError(f"Unsupported window index schema: {index.get('schema_version')!r}")
    return index
