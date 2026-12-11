"""Fold metadata for 24-case source-pretrained target adaptation."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping


TARGET_ADAPTIVE_FOLDS_SCHEMA_VERSION = "chbmit-target-adaptive-folds-v1"
TARGET_TIERS = {1: "C", 2: "B"}


def _case_ids(index: Mapping[str, Any]) -> set[str]:
    return {
        str(window.get("case_id", window["patient_id"]))
        for window in index.get("windows", [])
    }


def _eligible_event_counts(index: Mapping[str, Any]) -> dict[str, int]:
    statistics = dict(index.get("statistics") or {})
    rows = dict(statistics.get("patient_statistics") or {})
    counts = {
        str(case_id): int(row.get("eligible_prediction_event_count", 0))
        for case_id, row in rows.items()
    }
    if counts:
        return counts
    clusters: dict[str, set[str]] = {}
    for window in index.get("windows", []):
        if int(window["label"]) == 1:
            case_id = str(window.get("case_id", window["patient_id"]))
            clusters.setdefault(case_id, set()).add(str(window["cluster_id"]))
    return {case_id: len(values) for case_id, values in clusters.items()}


def build_target_adaptive_folds(
    chronological_index: Mapping[str, Any],
    corpus_index: Mapping[str, Any],
    source_development_count: int = 2,
) -> dict[str, Any]:
    """Build deterministic tiered folds without moving windows between events."""

    source_development_count = int(source_development_count)
    if source_development_count < 1:
        raise ValueError("source_development_count must be positive")
    corpus_cases = sorted(_case_ids(corpus_index))
    if len(corpus_cases) != 24:
        raise ValueError(
            f"target-adaptive protocol requires exactly 24 cases, found {len(corpus_cases)}"
        )
    if source_development_count >= len(corpus_cases) - 1:
        raise ValueError("source_development_count leaves no source-selection cases")
    event_counts = _eligible_event_counts(chronological_index)
    if set(event_counts) != set(corpus_cases):
        missing = sorted(set(corpus_cases).difference(event_counts))
        extra = sorted(set(event_counts).difference(corpus_cases))
        raise ValueError(
            f"chronological/corpus case mismatch; missing={missing}, extra={extra}"
        )

    folds: list[dict[str, Any]] = []
    tier_counts: Counter[str] = Counter()
    for fold_index, target_case in enumerate(corpus_cases):
        source_cases = [case_id for case_id in corpus_cases if case_id != target_case]
        development_cases: list[str] = []
        offset = 1
        while len(development_cases) < source_development_count:
            candidate = corpus_cases[(fold_index + offset) % len(corpus_cases)]
            offset += 1
            if candidate != target_case:
                development_cases.append(candidate)
        selection_cases = [
            case_id for case_id in source_cases if case_id not in development_cases
        ]
        event_count = event_counts[target_case]
        if event_count < 1:
            raise ValueError(f"target case {target_case} has no eligible prediction event")
        tier = TARGET_TIERS.get(event_count, "A")
        tier_counts[tier] += 1
        folds.append(
            {
                "fold_index": fold_index,
                "fold_id": f"target-adaptive-{fold_index:02d}",
                "target_case_id": target_case,
                "tier": tier,
                "eligible_prediction_event_count": event_count,
                "source_cases": source_cases,
                "source_selection_cases": selection_cases,
                "source_development_cases": development_cases,
                "adaptation_status": "zero_shot" if tier == "C" else "target_adaptive",
            }
        )
    payload = {
        "schema_version": TARGET_ADAPTIVE_FOLDS_SCHEMA_VERSION,
        "protocol": "target_adaptive_24case",
        "identity_unit": "recording_case",
        "case_count": len(corpus_cases),
        "source_development_count": source_development_count,
        "cases": corpus_cases,
        "tier_counts": {tier: int(tier_counts[tier]) for tier in ("A", "B", "C")},
        "folds": folds,
        "folds_by_case": {fold["target_case_id"]: fold for fold in folds},
    }
    validate_target_adaptive_folds(payload)
    return payload


def validate_target_adaptive_folds(payload: Mapping[str, Any]) -> None:
    if payload.get("schema_version") != TARGET_ADAPTIVE_FOLDS_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported target-adaptive fold schema: "
            f"{payload.get('schema_version')!r}"
        )
    cases = [str(item) for item in payload.get("cases", [])]
    if len(cases) != 24 or len(set(cases)) != 24:
        raise ValueError("target-adaptive folds require 24 unique cases")
    expected = set(cases)
    folds = list(payload.get("folds", []))
    if len(folds) != 24:
        raise ValueError("target-adaptive folds require exactly 24 folds")
    targets: Counter[str] = Counter()
    observed_tiers: Counter[str] = Counter()
    for expected_index, fold in enumerate(folds):
        if int(fold.get("fold_index", -1)) != expected_index:
            raise ValueError("target-adaptive fold indexes must be contiguous")
        target = str(fold.get("target_case_id"))
        source = set(fold.get("source_cases", []))
        selection = set(fold.get("source_selection_cases", []))
        development = set(fold.get("source_development_cases", []))
        if source != expected - {target}:
            raise ValueError(f"fold {expected_index} source cases are incomplete")
        if selection | development != source or selection & development:
            raise ValueError(f"fold {expected_index} source selection/development overlap")
        if target in source:
            raise ValueError(f"fold {expected_index} target appears in source cases")
        tier = str(fold.get("tier"))
        if tier not in {"A", "B", "C"}:
            raise ValueError(f"fold {expected_index} has invalid tier {tier!r}")
        targets[target] += 1
        observed_tiers[tier] += 1
    if targets != Counter({case_id: 1 for case_id in cases}):
        raise ValueError("every case must be the target exactly once")
    declared = {str(key): int(value) for key, value in payload.get("tier_counts", {}).items()}
    actual = {tier: int(observed_tiers[tier]) for tier in ("A", "B", "C")}
    if declared != actual:
        raise ValueError("target-adaptive tier_counts are inconsistent")


def save_target_adaptive_folds(payload: Mapping[str, Any], path: str | Path) -> Path:
    validate_target_adaptive_folds(payload)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(dict(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return destination


def load_target_adaptive_folds(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_target_adaptive_folds(payload)
    return payload
