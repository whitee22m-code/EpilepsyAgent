#!/usr/bin/env python3
"""Build CHB-MIT metadata and optional leakage-safe window indexes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from epilepsy.data import (  # noqa: E402
    PredictionProtocol,
    annotate_manifest_training_eligibility,
    assign_patient_splits,
    build_chbmit_manifest,
    build_window_index,
    save_manifest,
    save_window_index,
)


DEFAULT_DATASET_ROOT = Path("data/chbmit")


def _build_report(
    manifest: dict[str, object],
    window_index: dict[str, object],
    *,
    protocol_role: str,
) -> dict[str, object]:
    statistics = dict(window_index.get("statistics") or {})
    coverage = dict(statistics.get("patient_class_coverage") or {})
    split_rows = {
        str(row["patient_id"]): row for row in manifest.get("patient_splits", [])
    }
    excluded = []
    eligible_count = 0
    patient_ids = sorted(
        set(split_rows)
        | set(coverage)
        | set(dict(statistics.get("patient_statistics") or {}))
    )
    for patient_id in patient_ids:
        split_row = split_rows.get(patient_id, {})
        coverage_row = coverage.get(patient_id, {})
        eligible = bool(split_row.get("evaluation_eligible")) and bool(
            coverage_row.get("eligible")
        )
        if eligible:
            eligible_count += 1
        else:
            excluded.append(
                {
                    "patient_id": patient_id,
                    "split_status": split_row.get("status"),
                    "missing_labels_by_split": coverage_row.get(
                        "missing_labels_by_split", {}
                    ),
                }
            )
    return {
        "protocol_role": protocol_role,
        "eligible_patient_count": eligible_count,
        "excluded_patients": excluded,
        "patient_statistics": statistics.get("patient_statistics", {}),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output", type=Path, default=Path("artifacts/chbmit_manifest.json"))
    parser.add_argument("--windows-output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--include-incomplete-patients",
        action="store_true",
        help="Index audit-only patients lacking train/validation/test clusters.",
    )
    parser.add_argument(
        "--allow-single-class-splits",
        action="store_true",
        help=(
            "Audit-only mode: retain patients whose train/validation/test split lacks "
            "interictal or preictal windows. Such indexes are rejected by training."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")
    protocol = PredictionProtocol()
    manifest = build_chbmit_manifest(args.dataset_root, workers=args.workers)
    manifest = assign_patient_splits(manifest, protocol)
    payload: dict[str, object] = {
    }
    if args.windows_output:
        window_index = build_window_index(
            manifest,
            protocol,
            evaluation_eligible_only=not args.include_incomplete_patients,
            require_complete_class_coverage=not args.allow_single_class_splits,
        )
        windows_path = save_window_index(window_index, args.windows_output)
        manifest = annotate_manifest_training_eligibility(manifest, window_index)
        payload["window_index"] = str(windows_path.resolve())
        payload["window_statistics"] = window_index["statistics"]
        payload["report"] = _build_report(
            manifest, window_index, protocol_role="primary"
        )
    manifest_path = save_manifest(manifest, args.output)
    payload["manifest"] = str(manifest_path.resolve())
    payload["manifest_statistics"] = manifest["statistics"]
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
