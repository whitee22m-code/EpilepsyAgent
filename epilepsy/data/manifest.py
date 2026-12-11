"""Build a metadata-only, JSON-serializable CHB-MIT manifest."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

from .channels import (
    EXPLICITLY_EXCLUDED_RECORDS,
    STANDARD_18_BIPOLAR_CHANNELS,
    select_standard_channels,
)
from .edf import EDFHeader, read_edf_header
from .wfdb_annotations import compare_summary_and_sidecar, parse_seizure_sidecar


MANIFEST_SCHEMA_VERSION = "chbmit-manifest-v1"
PATIENT_GROUP_ALIASES: dict[str, str] = {}
SUBJECT_GROUP_ALIASES = {
    "chb01": "chb01_chb21",
    "chb21": "chb01_chb21",
}

_FILE_RE = re.compile(r"^File Name:\s*(\S+)\s*$", re.IGNORECASE)
_START_RE = re.compile(
    r"^Seizure(?:\s+\d+)?\s+Start Time:\s*([0-9]+(?:\.[0-9]+)?)\s+seconds\s*$",
    re.IGNORECASE,
)
_END_RE = re.compile(
    r"^Seizure(?:\s+\d+)?\s+End Time:\s*([0-9]+(?:\.[0-9]+)?)\s+seconds\s*$",
    re.IGNORECASE,
)
_COUNT_RE = re.compile(r"^Number of Seizures in File:\s*(\d+)\s*$", re.IGNORECASE)
_CLOCK_START_RE = re.compile(r"^File Start Time:\s*(\S+)\s*$", re.IGNORECASE)
_CLOCK_END_RE = re.compile(r"^File End Time:\s*(\S+)\s*$", re.IGNORECASE)
_RATE_RE = re.compile(r"^Data Sampling Rate:\s*([0-9.]+)\s*Hz\s*$", re.IGNORECASE)


def _relative_record_path(value: str) -> str:
    normalized = value.strip().replace("\\", "/")
    return normalized.lstrip("./")


def parse_summary(path: str | Path) -> dict[str, Any]:
    """Parse one case summary, including the unnumbered chb24 seizure format."""

    source = Path(path)
    records: dict[str, dict[str, Any]] = {}
    sampling_rate_hz: float | None = None
    current: dict[str, Any] | None = None
    pending_start: float | None = None

    for raw_line in source.read_text(encoding="latin-1", errors="replace").splitlines():
        line = raw_line.strip()
        rate_match = _RATE_RE.match(line)
        if rate_match:
            sampling_rate_hz = float(rate_match.group(1))
            continue
        file_match = _FILE_RE.match(line)
        if file_match:
            filename = file_match.group(1)
            current = records.setdefault(
                filename,
                {
                    "file_name": filename,
                    "file_start_time": None,
                    "file_end_time": None,
                    "declared_seizure_count": None,
                    "seizures": [],
                    "parse_warnings": [],
                },
            )
            pending_start = None
            continue
        if current is None:
            continue
        clock_match = _CLOCK_START_RE.match(line)
        if clock_match:
            current["file_start_time"] = clock_match.group(1)
            continue
        clock_match = _CLOCK_END_RE.match(line)
        if clock_match:
            current["file_end_time"] = clock_match.group(1)
            continue
        count_match = _COUNT_RE.match(line)
        if count_match:
            current["declared_seizure_count"] = int(count_match.group(1))
            continue
        start_match = _START_RE.match(line)
        if start_match:
            if pending_start is not None:
                current["parse_warnings"].append("unpaired_seizure_start")
            pending_start = float(start_match.group(1))
            continue
        end_match = _END_RE.match(line)
        if end_match:
            end_seconds = float(end_match.group(1))
            if pending_start is None:
                current["parse_warnings"].append("unpaired_seizure_end")
            else:
                current["seizures"].append(
                    {"start_seconds": pending_start, "end_seconds": end_seconds}
                )
            pending_start = None

    for record in records.values():
        if record["declared_seizure_count"] is None:
            record["parse_warnings"].append("missing_declared_seizure_count")
        elif record["declared_seizure_count"] != len(record["seizures"]):
            record["parse_warnings"].append("declared_seizure_count_mismatch")
    return {
        "path": str(source),
        "sampling_rate_hz": sampling_rate_hz,
        "records": records,
    }


def _parse_edf_datetime(header: EDFHeader) -> datetime:
    try:
        day, month, short_year = (int(item) for item in header.start_date.split("."))
        hour, minute, second = (int(item) for item in header.start_time.split("."))
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"Invalid EDF start date/time {header.start_date!r} {header.start_time!r}"
        ) from exc
    # EDF specifies 1985--2084 for two-digit years. CHB-MIT uses anonymized
    # dates, and only within-case ordering/differences are used here.
    year = 1900 + short_year if short_year >= 85 else 2000 + short_year
    return datetime(year, month, day, hour, minute, second)


def _read_lines(path: Path) -> list[str]:
    return [
        _relative_record_path(line)
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip()
    ]


def _safe_header(item: tuple[str, Path]) -> tuple[str, EDFHeader | None, str | None]:
    relative_path, absolute_path = item
    try:
        return relative_path, read_edf_header(absolute_path), None
    except (OSError, ValueError) as exc:
        return relative_path, None, f"{type(exc).__name__}: {exc}"


def _crosscheck_annotation(
    relative_path: str,
    summary: dict[str, Any] | None,
    records_with_seizures: set[str],
    sidecar_path: Path,
) -> tuple[dict[str, Any], bool, list[str]]:
    """Return serializable annotation provenance and a fail-closed validity flag."""

    summary_seizures = [] if summary is None else list(summary.get("seizures", ()))
    warnings: list[str] = []
    sidecar_payload: dict[str, Any] | None = None
    if sidecar_path.is_file():
        try:
            sidecar = parse_seizure_sidecar(sidecar_path)
            sidecar_payload = sidecar.to_dict()
            matches, compare_warnings = compare_summary_and_sidecar(summary_seizures, sidecar)
            warnings.extend(compare_warnings)
            verified = bool(summary is not None and matches)
        except (OSError, ValueError) as exc:
            warnings.append(f"sidecar_parse_failed:{type(exc).__name__}")
            verified = False
    elif summary is None:
        verified = relative_path not in records_with_seizures
        warnings.append("summary_missing_negative_inferred_from_indexes")
    elif summary_seizures:
        verified = False
        warnings.append("positive_summary_sidecar_missing")
    else:
        # Negative records do not ship a sidecar; summary plus RECORDS index is
        # the available negative annotation contract.
        verified = True
    if summary is not None and bool(summary_seizures) != (relative_path in records_with_seizures):
        warnings.append("summary_records_with_seizures_disagree")
    payload = {
        "status": "verified_with_warnings"
        if verified and warnings
        else "verified"
        if verified
        else "unverified",
        "verified": verified,
        "summary_present": summary is not None,
        "sidecar_present": sidecar_path.is_file(),
        "listed_with_seizures": relative_path in records_with_seizures,
        "summary_seizures": summary_seizures,
        "sidecar": sidecar_payload,
        "warnings": sorted(set(warnings)),
    }
    return payload, verified, sorted(set(warnings))


def _patient_id(case_id: str) -> str:
    return PATIENT_GROUP_ALIASES.get(case_id, case_id)


def subject_id_for_case(case_id: str) -> str:
    """Return biological identity without changing case-specific identity."""

    return SUBJECT_GROUP_ALIASES.get(case_id, case_id)


def build_chbmit_manifest(
    dataset_root: str | Path,
    *,
    workers: int = 8,
    expected_sampling_rate_hz: float = 256.0,
    continuity_tolerance_seconds: float = 1.0,
) -> dict[str, Any]:
    """Build the real manifest by reading only indexes, summaries, and EDF headers."""

    root = Path(dataset_root).expanduser().resolve()
    records_path = root / "RECORDS"
    seizure_records_path = root / "RECORDS-WITH-SEIZURES"
    if not records_path.is_file():
        raise FileNotFoundError(f"Missing CHB-MIT RECORDS file: {records_path}")
    if not seizure_records_path.is_file():
        raise FileNotFoundError(
            f"Missing CHB-MIT RECORDS-WITH-SEIZURES file: {seizure_records_path}"
        )

    record_paths = _read_lines(records_path)
    if len(record_paths) != len(set(record_paths)):
        raise ValueError("RECORDS contains duplicate paths")
    records_with_seizures = set(_read_lines(seizure_records_path))
    unknown_positive = sorted(records_with_seizures.difference(record_paths))
    if unknown_positive:
        raise ValueError(f"Seizure index references unknown records: {unknown_positive}")

    summaries: dict[str, dict[str, Any]] = {}
    for summary_path in sorted(root.glob("chb*/chb*-summary.txt")):
        parsed = parse_summary(summary_path)
        case_id = summary_path.parent.name
        for filename, item in parsed["records"].items():
            summaries[f"{case_id}/{filename}"] = item

    jobs = [(item, root / item) for item in record_paths]
    if workers <= 1:
        header_results = [_safe_header(item) for item in jobs]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            header_results = list(executor.map(_safe_header, jobs))

    records: list[dict[str, Any]] = []
    for relative_path, header, header_error in header_results:
        absolute_path = root / relative_path
        case_id = relative_path.split("/", 1)[0]
        summary = summaries.get(relative_path)
        sidecar_path = Path(f"{absolute_path}.seizures")
        annotation_payload, annotation_verified, annotation_warnings = _crosscheck_annotation(
            relative_path, summary, records_with_seizures, sidecar_path
        )
        exclusion_reasons: list[str] = []
        explicit_reason = EXPLICITLY_EXCLUDED_RECORDS.get(relative_path)
        if explicit_reason:
            exclusion_reasons.append(explicit_reason)

        if header is None:
            exclusion_reasons.append("unreadable_edf_header")
            records.append(
                {
                    "record_id": Path(relative_path).stem,
                    "case_id": case_id,
                    "patient_id": _patient_id(case_id),
                    "subject_id": subject_id_for_case(case_id),
                    "relative_path": relative_path,
                    "included": False,
                    "exclusion_reasons": exclusion_reasons,
                    "header_error": header_error,
                    "annotation": {
                        **annotation_payload,
                        "warnings": annotation_warnings,
                        "seizures": [] if summary is None else summary["seizures"],
                    },
                }
            )
            continue

        selection = select_standard_channels(header.labels)
        if selection.missing_channels:
            exclusion_reasons.append(
                "missing_core_channels:" + ",".join(selection.missing_channels)
            )
        selected_rates = [
            header.sampling_rates_hz[index] for index in selection.selected_indices
        ]
        if selected_rates and any(
            abs(value - expected_sampling_rate_hz) > 1e-6 for value in selected_rates
        ):
            exclusion_reasons.append("unexpected_selected_channel_sampling_rate")
        if selected_rates and any(
            abs(value - selected_rates[0]) > 1e-6 for value in selected_rates
        ):
            exclusion_reasons.append("inconsistent_selected_channel_sampling_rates")
        if summary is not None and summary.get("seizures") and not annotation_verified:
            exclusion_reasons.append("annotation_crosscheck_failed")
        try:
            start_datetime = _parse_edf_datetime(header)
        except ValueError:
            start_datetime = None
            exclusion_reasons.append("invalid_edf_start_datetime")

        seizures = [] if summary is None else summary["seizures"]
        valid_seizures: list[dict[str, float]] = []
        for seizure in seizures:
            start_seconds = float(seizure["start_seconds"])
            end_seconds = float(seizure["end_seconds"])
            if not 0 <= start_seconds < end_seconds <= header.duration_seconds + 1e-6:
                annotation_warnings.append("seizure_outside_record_boundary")
            else:
                valid_seizures.append(
                    {"start_seconds": start_seconds, "end_seconds": end_seconds}
                )

        records.append(
            {
                "record_id": Path(relative_path).stem,
                "case_id": case_id,
                "patient_id": _patient_id(case_id),
                "subject_id": subject_id_for_case(case_id),
                "relative_path": relative_path,
                "included": not exclusion_reasons,
                "exclusion_reasons": exclusion_reasons,
                "header_error": header_error,
                "start_datetime": None if start_datetime is None else start_datetime.isoformat(),
                "end_datetime": None
                if start_datetime is None
                else (start_datetime + timedelta(seconds=header.duration_seconds)).isoformat(),
                "duration_seconds": header.duration_seconds,
                "sample_rate_hz": selected_rates[0] if selected_rates else None,
                "edf": header.to_dict(),
                "channels": selection.to_dict(),
                "annotation": {
                    **annotation_payload,
                    "warnings": sorted(set(annotation_warnings)),
                    "summary_start_time": None if summary is None else summary["file_start_time"],
                    "summary_end_time": None if summary is None else summary["file_end_time"],
                    "declared_seizure_count": None
                    if summary is None
                    else summary["declared_seizure_count"],
                    "seizures": valid_seizures,
                },
            }
        )

    by_case: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_case.setdefault(record["case_id"], []).append(record)
    for case_id, case_records in sorted(by_case.items()):
        dated = [item for item in case_records if item.get("start_datetime")]
        dated.sort(key=lambda item: (item["start_datetime"], item["relative_path"]))
        if not dated:
            continue
        origin = datetime.fromisoformat(dated[0]["start_datetime"])
        previous: dict[str, Any] | None = None
        segment_index = 0
        for record in dated:
            start = datetime.fromisoformat(record["start_datetime"])
            end = datetime.fromisoformat(record["end_datetime"])
            record["timeline_start_seconds"] = (start - origin).total_seconds()
            record["timeline_end_seconds"] = (end - origin).total_seconds()
            if previous is None:
                gap_seconds = None
                continuous = False
            else:
                previous_end = datetime.fromisoformat(previous["end_datetime"])
                gap_seconds = (start - previous_end).total_seconds()
                continuous = abs(gap_seconds) <= continuity_tolerance_seconds
                if not continuous:
                    segment_index += 1
            record["continuity"] = {
                "previous_record": None if previous is None else previous["relative_path"],
                "gap_from_previous_seconds": gap_seconds,
                "continuous_with_previous": continuous,
                "segment_id": f"{case_id}:segment-{segment_index:03d}",
            }
            previous = record

    # Each CHB-MIT case directory is treated as its own configured patient ID.
    # The generic multi-case stitching path remains for any future aliases.
    cases_by_patient: dict[str, list[str]] = {}
    case_order = list(dict.fromkeys(item.split("/", 1)[0] for item in record_paths))
    for case_id in case_order:
        cases_by_patient.setdefault(_patient_id(case_id), []).append(case_id)
    for patient_id, patient_cases in cases_by_patient.items():
        cursor = 0.0
        previous_record: dict[str, Any] | None = None
        for case_index, case_id in enumerate(patient_cases):
            case_records = [
                item
                for item in by_case.get(case_id, ())
                if item.get("timeline_start_seconds") is not None
            ]
            case_records.sort(
                key=lambda item: (item["timeline_start_seconds"], item["relative_path"])
            )
            if not case_records:
                continue
            local_origin = case_records[0]["timeline_start_seconds"]
            session_gap = 0.0 if case_index == 0 else 86400.0
            offset = cursor + session_gap - local_origin
            for record in case_records:
                record["timeline_start_seconds"] += offset
                record["timeline_end_seconds"] += offset
                record["patient_session_index"] = case_index
                record["patient_timeline_offset_seconds"] = offset
            if previous_record is not None:
                first = case_records[0]
                first["continuity"] = {
                    "previous_record": previous_record["relative_path"],
                    "gap_from_previous_seconds": session_gap,
                    "continuous_with_previous": False,
                    "segment_id": f"{patient_id}:session-{case_index:02d}",
                    "synthetic_cross_admission_gap": True,
                }
            cursor = max(item["timeline_end_seconds"] for item in case_records)
            previous_record = case_records[-1]

    all_events: list[dict[str, Any]] = []
    for record in records:
        if record.get("timeline_start_seconds") is None:
            continue
        start = datetime.fromisoformat(record["start_datetime"])
        for seizure_index, seizure in enumerate(record["annotation"]["seizures"], start=1):
            onset = record["timeline_start_seconds"] + seizure["start_seconds"]
            offset = record["timeline_start_seconds"] + seizure["end_seconds"]
            seizure_id = f"{record['record_id']}:seizure-{seizure_index:02d}"
            seizure.update(
                {
                    "seizure_id": seizure_id,
                    "onset_timeline_seconds": onset,
                    "end_timeline_seconds": offset,
                    "onset_datetime": (
                        start + timedelta(seconds=seizure["start_seconds"])
                    ).isoformat(),
                    "end_datetime": (
                        start + timedelta(seconds=seizure["end_seconds"])
                    ).isoformat(),
                }
            )
            all_events.append(
                {
                    "seizure_id": seizure_id,
                    "patient_id": record["patient_id"],
                    "case_id": record["case_id"],
                    "subject_id": record["subject_id"],
                    "record_id": record["record_id"],
                    "relative_path": record["relative_path"],
                    "record_included": record["included"],
                    "annotation_verified": bool(record["annotation"].get("verified", False)),
                    "onset_timeline_seconds": onset,
                    "end_timeline_seconds": offset,
                    "onset_datetime": seizure["onset_datetime"],
                    "end_datetime": seizure["end_datetime"],
                }
            )

    included = [item for item in records if item["included"]]
    excluded = [item for item in records if not item["included"]]
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "CHB-MIT Scalp EEG Database",
            "version": "1.0.0",
            "root": str(root),
            "records_file": "RECORDS",
            "records_with_seizures_file": "RECORDS-WITH-SEIZURES",
        },
        "protocol_defaults": {
            "channels": list(STANDARD_18_BIPOLAR_CHANNELS),
            "expected_sampling_rate_hz": expected_sampling_rate_hz,
            "continuity_tolerance_seconds": continuity_tolerance_seconds,
        },
        "statistics": {
            "record_count": len(records),
            "included_record_count": len(included),
            "excluded_record_count": len(excluded),
            "case_count": len(by_case),
            "patient_count": len(cases_by_patient),
            "seizure_count": len(all_events),
            "included_record_seizure_count": sum(
                1 for item in all_events if item["record_included"]
            ),
        },
        "excluded_files": [
            {
                "relative_path": item["relative_path"],
                "reasons": item["exclusion_reasons"],
            }
            for item in excluded
        ],
        "records": records,
        "seizures": sorted(
            all_events,
            key=lambda item: (item["patient_id"], item["onset_timeline_seconds"]),
        ),
    }


def save_manifest(manifest: dict[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return destination


def load_manifest(path: str | Path) -> dict[str, Any]:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported manifest schema: {manifest.get('schema_version')!r}"
        )
    return manifest


def records_by_case(
    manifest: dict[str, Any], *, included_only: bool = True
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in manifest["records"]:
        if included_only and not record["included"]:
            continue
        grouped.setdefault(record["case_id"], []).append(record)
    for records in grouped.values():
        records.sort(
            key=lambda item: (
                float(item.get("timeline_start_seconds", float("inf"))),
                item["relative_path"],
            )
        )
    return grouped


def iter_seizures(
    manifest: dict[str, Any], *, included_only: bool = True
) -> Iterable[dict[str, Any]]:
    for seizure in manifest["seizures"]:
        if included_only and not seizure["record_included"]:
            continue
        yield seizure
