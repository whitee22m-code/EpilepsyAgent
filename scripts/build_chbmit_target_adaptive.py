#!/usr/bin/env python3
"""Build extended chronological windows and 24 target-adaptive fold metadata."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from epilepsy.data import (  # noqa: E402
    PredictionProtocol,
    assign_patient_splits,
    build_target_adaptive_folds,
    build_window_index,
    load_manifest,
    load_window_index,
    save_target_adaptive_folds,
    save_window_index,
)


def _protocol(config: Mapping[str, object]) -> PredictionProtocol:
    values = dict(config.get("protocol") or {})  # type: ignore[arg-type]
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/epilepsy_target_adaptive_config.json"),
    )
    parser.add_argument(
        "--manifest", type=Path, help="Override config.dataset.manifest_path."
    )
    parser.add_argument("--corpus-window-index", type=Path, default=None)
    parser.add_argument("--chronological-output", type=Path, default=None)
    parser.add_argument("--folds-output", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if not isinstance(config, Mapping):
        raise SystemExit("--config root must be a JSON object")
    dataset = dict(config.get("dataset") or {})
    protocol_values = dict(config.get("protocol") or {})
    corpus_path = args.corpus_window_index or Path(
        dataset.get("window_index_path") or "artifacts/chbmit_loso_windows.json"
    )
    chronological_path = args.chronological_output or Path(
        dataset.get("chronological_window_index_path")
        or "artifacts/chbmit_target_adaptive_windows.json"
    )
    folds_path = args.folds_output or Path(
        dataset.get("folds_path") or "artifacts/chbmit_target_adaptive_folds.json"
    )
    protocol = _protocol(config)
    protocol.validate()
    manifest_path = args.manifest or Path(
        dataset.get("manifest_path") or "artifacts/chbmit_manifest.json"
    )
    manifest = assign_patient_splits(load_manifest(manifest_path), protocol)
    chronological = build_window_index(
        manifest,
        protocol,
        evaluation_eligible_only=False,
        require_complete_class_coverage=False,
    )
    corpus = load_window_index(corpus_path)
    folds = build_target_adaptive_folds(
        chronological,
        corpus,
        source_development_count=int(
            protocol_values.get("source_development_count", 2)
        ),
    )
    saved_windows = save_window_index(chronological, chronological_path)
    saved_folds = save_target_adaptive_folds(folds, folds_path)
    print(
        json.dumps(
            {
                "chronological_window_index": str(saved_windows.resolve()),
                "fold_manifest": str(saved_folds.resolve()),
                "fold_count": len(folds["folds"]),
                "tier_counts": folds["tier_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
