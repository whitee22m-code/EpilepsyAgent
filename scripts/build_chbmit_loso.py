#!/usr/bin/env python3
"""Build split-neutral CHB-MIT windows and 24 recording-case LOSO folds."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from epilepsy.data import (  # noqa: E402
    PredictionProtocol,
    assign_patient_splits,
    build_chbmit_manifest,
    build_loso_folds,
    build_loso_window_index,
    load_manifest,
    save_loso_folds,
    save_manifest,
    save_window_index,
)


DEFAULT_DATASET_ROOT = Path("data/chbmit")


def _build_report(
    window_index: Mapping[str, Any],
    folds: Mapping[str, Any],
    *,
    protocol_role: str,
    expected_case_count: int,
) -> dict[str, Any]:
    actual_case_count = int(folds.get("case_count", 0))
    if actual_case_count != int(expected_case_count):
        raise ValueError(
            f"LOSO expected {expected_case_count} case IDs, "
            f"found {actual_case_count}"
        )
    statistics = dict(window_index.get("statistics") or {})
    return {
        "protocol_role": protocol_role,
        "expected_case_count": int(expected_case_count),
        "actual_case_count": actual_case_count,
        "identity_unit": folds.get("identity_unit", "recording_case"),
        "known_identity_limitation": folds.get("known_identity_limitation"),
        "fold_count": len(folds.get("folds", [])),
        "patient_statistics": statistics.get("patient_statistics", {}),
        "case_label_coverage": folds.get("case_label_coverage", {}),
    }


def _artifact_paths_from_config(
    config: Mapping[str, Any],
    windows_override: Path | None,
    folds_override: Path | None,
) -> tuple[Path, Path]:
    """Resolve outputs without allowing robustness runs to overwrite primary artifacts."""

    dataset_config = dict(config.get("dataset") or {})
    windows_path = windows_override or Path(
        dataset_config.get("window_index_path")
        or "artifacts/chbmit_loso_windows.json"
    )
    folds_path = folds_override or Path(
        dataset_config.get("folds_path")
        or "artifacts/chbmit_loso_folds.json"
    )
    return Path(windows_path), Path(folds_path)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/epilepsy_loso_config.json"),
        help="Source of the LOSO prediction protocol values.",
    )
    parser.add_argument("--dataset-root", type=Path, help="Override config.dataset.root.")
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/chbmit_manifest.json"))
    parser.add_argument(
        "--windows-output",
        type=Path,
        default=None,
        help="Override config.dataset.window_index_path.",
    )
    parser.add_argument(
        "--folds-output",
        type=Path,
        default=None,
        help="Override config.dataset.folds_path.",
    )
    parser.add_argument("--validation-cases", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--refresh-manifest",
        action="store_true",
        help="Rescan EDF metadata instead of loading --manifest.",
    )
    return parser


def _protocol_from_config(config: Mapping[str, Any]) -> PredictionProtocol:
    values = dict(config.get("protocol") or {})
    defaults = PredictionProtocol()
    return PredictionProtocol(
        sop_seconds=float(values.get("sop_seconds", defaults.sop_seconds)),
        sph_seconds=float(values.get("sph_seconds", defaults.sph_seconds)),
        window_seconds=float(values.get("window_seconds", defaults.window_seconds)),
        stride_seconds=float(values.get("stride_seconds", defaults.stride_seconds)),
        interictal_guard_seconds=float(
            values.get("interictal_guard_seconds", defaults.interictal_guard_seconds)
        ),
        postictal_guard_seconds=float(
            values.get("postictal_guard_seconds", defaults.postictal_guard_seconds)
        ),
        cluster_gap_seconds=float(
            values.get("cluster_gap_seconds", defaults.cluster_gap_seconds)
        ),
    )


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.validation_cases < 1:
        raise SystemExit("--validation-cases must be positive")
    if args.workers < 1:
        raise SystemExit("--workers must be positive")

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if not isinstance(config, Mapping):
        raise SystemExit("--config root must be a JSON object")
    protocol = _protocol_from_config(config)
    protocol.validate()
    windows_output, folds_output = _artifact_paths_from_config(
        config,
        args.windows_output,
        args.folds_output,
    )
    if args.refresh_manifest or not args.manifest.is_file():
        dataset = dict(config.get("dataset") or {})
        dataset_root = args.dataset_root or Path(dataset.get("root") or DEFAULT_DATASET_ROOT)
        manifest = build_chbmit_manifest(dataset_root, workers=args.workers)
        manifest = assign_patient_splits(manifest, protocol)
        save_manifest(manifest, args.manifest)
    else:
        manifest = load_manifest(args.manifest)

    window_index = build_loso_window_index(manifest, protocol)
    windows_path = save_window_index(window_index, windows_output)
    folds = build_loso_folds(
        window_index,
        validation_case_count=args.validation_cases,
    )
    folds_path = save_loso_folds(folds, folds_output)
    protocol_config = dict(config.get("protocol") or {})
    report = _build_report(
        window_index,
        folds,
        protocol_role=str(config.get("analysis_role") or "primary"),
        expected_case_count=int(protocol_config.get("outer_fold_count", 24)),
    )
    print(
        json.dumps(
            {
                "window_index": str(windows_path.resolve()),
                "fold_manifest": str(folds_path.resolve()),
                "statistics": window_index["statistics"],
                "fold_count": len(folds["folds"]),
                "case_count": folds["case_count"],
                "report": report,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
