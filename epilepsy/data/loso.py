"""Versioned recording-case leave-one-out fold manifests."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

from .manifest import subject_id_for_case


LOSO_FOLDS_SCHEMA_VERSION = "chbmit-case-id-loso-folds-v2"
LOSO_SPLITS = ("train", "validation", "test")


def _case_inventory(window_index: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    inventory: dict[str, dict[str, Any]] = {}
    for window in window_index.get("windows", []):
        case_id = str(window.get("case_id", window["patient_id"]))
        subject_id = subject_id_for_case(case_id)
        item = inventory.setdefault(
            case_id,
            {"subject_id": subject_id, "labels": set(), "label_counts": Counter()},
        )
        if item["subject_id"] != subject_id:
            raise ValueError(f"case {case_id!r} has inconsistent subject aliases")
        label = int(window["label"])
        item["labels"].add(label)
        item["label_counts"][label] += 1
    if not inventory:
        raise ValueError("LOSO window index contains no cases")
    return inventory


def _split_statistics(
    case_ids: list[str], inventory: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    interictal = sum(int(inventory[item]["label_counts"][0]) for item in case_ids)
    preictal = sum(int(inventory[item]["label_counts"][1]) for item in case_ids)
    return {
        "case_count": len(case_ids),
        "interictal_windows": interictal,
        "preictal_windows": preictal,
        "window_count": interictal + preictal,
    }


def build_loso_folds(
    window_index: Mapping[str, Any], validation_case_count: int = 2
) -> dict[str, Any]:
    """Build deterministic cyclic folds over recording case IDs."""

    inventory = _case_inventory(window_index)
    cases = sorted(inventory)
    validation_case_count = int(validation_case_count)
    if validation_case_count < 1:
        raise ValueError("validation_case_count must be positive")
    if len(cases) < validation_case_count + 2:
        raise ValueError(
            "case-ID LOSO requires at least one train, one test, and the "
            "requested validation cases"
        )

    folds = []
    for fold_index, test_case in enumerate(cases):
        validation_cases = [
            cases[(fold_index + offset) % len(cases)]
            for offset in range(1, validation_case_count + 1)
        ]
        held_out = {test_case, *validation_cases}
        train_cases = [item for item in cases if item not in held_out]
        split_cases = {
            "train": train_cases,
            "validation": validation_cases,
            "test": [test_case],
        }
        folds.append(
            {
                "fold_index": fold_index,
                "fold_id": f"case-loso-{fold_index:02d}",
                "test_case_id": test_case,
                "train_cases": train_cases,
                "validation_cases": validation_cases,
                "test_cases": [test_case],
                "statistics": {
                    split: _split_statistics(case_ids, inventory)
                    for split, case_ids in split_cases.items()
                },
            }
        )

    payload = {
        "schema_version": LOSO_FOLDS_SCHEMA_VERSION,
        "source_window_schema_version": window_index.get("schema_version"),
        "protocol": "case_id_loso",
        "identity_unit": "recording_case",
        "validation_policy": "next_cases_in_sorted_cyclic_order",
        "validation_case_count": validation_case_count,
        "case_count": len(cases),
        "cases": cases,
        "case_subject_aliases": {
            case_id: str(item["subject_id"])
            for case_id, item in sorted(inventory.items())
        },
        "known_identity_limitation": (
            "chb01 and chb21 are separate recording cases from the same person; "
            "case-ID LOSO is not biological-subject LOSO"
        ),
        "case_label_coverage": {
            case_id: {
                "both_labels": item["labels"] == {0, 1},
                "missing_labels": [
                    label for label in (0, 1) if label not in item["labels"]
                ],
            }
            for case_id, item in sorted(inventory.items())
        },
        "folds": folds,
    }
    validate_loso_folds(payload)
    return payload


def validate_loso_folds(payload: Mapping[str, Any]) -> None:
    if payload.get("schema_version") != LOSO_FOLDS_SCHEMA_VERSION:
        raise ValueError(f"Unsupported LOSO fold schema: {payload.get('schema_version')!r}")
    cases = [str(item) for item in payload.get("cases", [])]
    if len(cases) != len(set(cases)) or not cases:
        raise ValueError("LOSO cases must be non-empty and unique")
    if int(payload.get("case_count", -1)) != len(cases):
        raise ValueError("LOSO case_count is inconsistent")
    expected = set(cases)
    folds = list(payload.get("folds", []))
    if len(folds) != len(cases):
        raise ValueError("LOSO requires exactly one outer fold per case")
    test_counts: Counter[str] = Counter()
    for expected_index, fold in enumerate(folds):
        if int(fold.get("fold_index", -1)) != expected_index:
            raise ValueError("LOSO fold indexes must be contiguous and ordered")
        split_sets = {
            split: set(fold.get(f"{split}_cases", [])) for split in LOSO_SPLITS
        }
        if set.union(*split_sets.values()) != expected:
            raise ValueError(f"fold {expected_index} does not cover every case")
        for left, right in (
            ("train", "validation"),
            ("train", "test"),
            ("validation", "test"),
        ):
            if split_sets[left] & split_sets[right]:
                raise ValueError(f"fold {expected_index} has overlapping {left}/{right} cases")
        if len(split_sets["test"]) != 1:
            raise ValueError(f"fold {expected_index} must contain one test case")
        test_case_id = str(fold.get("test_case_id"))
        if split_sets["test"] != {test_case_id}:
            raise ValueError(f"fold {expected_index} test_case_id is inconsistent")
        test_counts[test_case_id] += 1
    if test_counts != Counter({case_id: 1 for case_id in cases}):
        raise ValueError("every LOSO case must be the outer test case exactly once")


def save_loso_folds(payload: Mapping[str, Any], path: str | Path) -> Path:
    validate_loso_folds(payload)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(dict(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return destination


def load_loso_folds(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_loso_folds(payload)
    return payload
