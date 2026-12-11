from __future__ import annotations

import unittest
import json
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from epilepsy.data import (
    build_target_adaptive_datasets,
    build_target_adaptive_folds,
    save_target_adaptive_folds,
    save_window_index,
)
from epilepsy.data.windows import WindowReference
from epilepsy.training.loaders import case_class_weights, target_adaptation_weights


TIER_A_CASES = {
    "chb01", "chb04", "chb05", "chb06", "chb07", "chb08", "chb09",
    "chb10", "chb12", "chb13", "chb14", "chb15", "chb18", "chb22",
}
TIER_B_CASES = {
    "chb02", "chb03", "chb11", "chb16", "chb17", "chb19", "chb20", "chb21",
}


def _window(case_id: str, split: str, label: int, ordinal: int) -> dict:
    return {
        "window_id": f"{case_id}:{split}:{label}:{ordinal}",
        "patient_id": case_id,
        "case_id": case_id,
        "subject_id": "chb01_chb21" if case_id in {"chb01", "chb21"} else case_id,
        "record_id": f"{case_id}-record",
        "relative_path": f"{case_id}/record.edf",
        "split": split,
        "label": label,
        "label_name": "preictal" if label else "interictal",
        "start_seconds": float(ordinal * 30),
        "end_seconds": float((ordinal + 1) * 30),
        "timeline_start_seconds": float(ordinal * 30),
        "timeline_end_seconds": float((ordinal + 1) * 30),
        "start_sample": ordinal * 7680,
        "end_sample": (ordinal + 1) * 7680,
        "sample_rate_hz": 256.0,
        "cluster_id": f"{case_id}-{split}-cluster",
        "seizure_id": f"{case_id}-{split}-seizure" if label else "",
        "seizure_onset_seconds": 2100.0 if label else None,
    }


def target_adaptive_fixture() -> tuple[dict, dict]:
    chronological = []
    corpus = []
    statistics = {}
    for number in range(1, 25):
        case_id = f"chb{number:02d}"
        if case_id in TIER_A_CASES:
            splits = ("train", "validation", "test")
            eligible_events = 3
        elif case_id in TIER_B_CASES:
            splits = ("train", "test")
            eligible_events = 2
        else:
            splits = ("train",)
            eligible_events = 1
        statistics[case_id] = {"eligible_prediction_event_count": eligible_events}
        ordinal = 0
        for split in splits:
            for label in (0, 1):
                chronological.append(_window(case_id, split, label, ordinal))
                ordinal += 1
        for label in (0, 1):
            corpus.append(_window(case_id, "corpus", label, label))
    return (
        {
            "schema_version": "chbmit-window-index-v2",
            "statistics": {"patient_statistics": statistics},
            "windows": chronological,
        },
        {"schema_version": "chbmit-loso-window-index-v1", "windows": corpus},
    )


class TargetAdaptiveFoldTests(unittest.TestCase):
    def test_builds_all_24_tiered_target_folds(self) -> None:
        chronological, corpus = target_adaptive_fixture()

        payload = build_target_adaptive_folds(chronological, corpus)

        self.assertEqual(len(payload["folds"]), 24)
        self.assertEqual(payload["tier_counts"], {"A": 14, "B": 8, "C": 2})
        self.assertEqual(payload["folds_by_case"]["chb01"]["tier"], "A")
        self.assertEqual(payload["folds_by_case"]["chb02"]["tier"], "B")
        self.assertEqual(payload["folds_by_case"]["chb23"]["tier"], "C")
        for fold in payload["folds"]:
            self.assertEqual(len(fold["source_cases"]), 23)
            self.assertNotIn(fold["target_case_id"], fold["source_cases"])
            self.assertEqual(len(fold["source_development_cases"]), 2)

    def test_tier_datasets_never_expose_target_test_to_optimization(self) -> None:
        chronological, corpus = target_adaptive_fixture()
        folds = build_target_adaptive_folds(chronological, corpus)

        for case_id in ("chb01", "chb02", "chb23"):
            fold_index = folds["folds_by_case"][case_id]["fold_index"]
            datasets = build_target_adaptive_datasets(
                "/unused", chronological, corpus, folds, fold_index, case_id
            )
            test_ids = {window.window_id for window in datasets["test"].windows}
            for name, dataset in datasets.items():
                if name != "test":
                    self.assertTrue(
                        test_ids.isdisjoint(window.window_id for window in dataset.windows),
                        msg=f"{case_id} test leaked into {name}",
                    )

        tier_a = build_target_adaptive_datasets(
            "/unused", chronological, corpus, folds, 0, "chb01"
        )
        self.assertIn("target_validation", tier_a)
        self.assertIn("adaptation_refit", tier_a)

        tier_b_index = folds["folds_by_case"]["chb02"]["fold_index"]
        tier_b = build_target_adaptive_datasets(
            "/unused", chronological, corpus, folds, tier_b_index, "chb02"
        )
        self.assertNotIn("target_validation", tier_b)
        self.assertTrue(
            any(window.case_id == "chb02" for window in tier_b["adaptation_refit"].windows)
        )

        tier_c_index = folds["folds_by_case"]["chb23"]["fold_index"]
        tier_c = build_target_adaptive_datasets(
            "/unused", chronological, corpus, folds, tier_c_index, "chb23"
        )
        self.assertNotIn("target_validation", tier_c)
        self.assertNotIn("adaptation_selection", tier_c)
        self.assertNotIn("adaptation_refit", tier_c)
        self.assertEqual(
            {window.case_id for window in tier_c["test"].windows}, {"chb23"}
        )

    def test_all_folds_cli_resolves_target_adaptive_case_ids(self) -> None:
        from train import _resolve_training_targets

        chronological, corpus = target_adaptive_fixture()
        folds = build_target_adaptive_folds(chronological, corpus)
        with TemporaryDirectory() as directory:
            path = save_target_adaptive_folds(folds, Path(directory) / "folds.json")
            targets = _resolve_training_targets(
                Namespace(patient=None, all_folds=True, fold_index=0),
                {
                    "protocol": {"mode": "target_adaptive_24case"},
                    "dataset": {"folds_path": str(path)},
                },
            )
        self.assertEqual(len(targets), 24)
        self.assertEqual(targets[0], ("chb01", 0))
        self.assertEqual(targets[-1], ("chb24", 23))

    def test_target_adaptive_config_selects_24_independent_expert_folds(self) -> None:
        project_root = Path(__file__).parents[1]
        config = json.loads(
            (project_root / "configs/epilepsy_target_adaptive_config.json").read_text()
        )
        self.assertEqual(config["protocol"]["mode"], "target_adaptive_24case")
        self.assertEqual(config["protocol"]["outer_fold_count"], 24)
        self.assertEqual(config["training"]["target_batch_fraction"], 0.5)
        self.assertTrue(config["training"]["independent_experts"])
        self.assertEqual(
            config["training"]["loader_factory"],
            "epilepsy.training:build_target_adaptive_loaders",
        )
        self.assertEqual(
            config["dataset"]["folds_path"],
            "artifacts/chbmit_target_adaptive_folds.json",
        )


class BalancedSamplingTests(unittest.TestCase):
    @staticmethod
    def _references(case_id: str, label: int, count: int) -> list[WindowReference]:
        return [
            WindowReference.from_dict(_window(case_id, "train", label, ordinal))
            for ordinal in range(count)
        ]

    def test_case_class_weights_equalize_case_and_label_mass(self) -> None:
        windows = (
            self._references("small", 0, 2)
            + self._references("small", 1, 4)
            + self._references("large", 0, 20)
            + self._references("large", 1, 40)
        )

        weights = case_class_weights(windows)

        masses = {}
        for window, weight in zip(windows, weights.tolist()):
            masses[(window.case_id, window.label)] = (
                masses.get((window.case_id, window.label), 0.0) + weight
            )
        for mass in masses.values():
            self.assertAlmostEqual(mass, 0.25)
        self.assertAlmostEqual(float(weights.sum()), 1.0)

    def test_target_adaptation_weights_reserve_requested_target_mass(self) -> None:
        windows = (
            self._references("source1", 0, 4)
            + self._references("source1", 1, 4)
            + self._references("source2", 0, 8)
            + self._references("source2", 1, 8)
            + self._references("target", 0, 2)
            + self._references("target", 1, 2)
        )

        weights = target_adaptation_weights(windows, "target", 0.5)

        target_mass = sum(
            float(weight)
            for window, weight in zip(windows, weights)
            if window.case_id == "target"
        )
        self.assertTrue(torch.isclose(weights.sum(), torch.tensor(1.0)))
        self.assertAlmostEqual(target_mass, 0.5)

    def test_target_adaptive_loaders_balance_training_but_not_evaluation(self) -> None:
        from torch.utils.data import SequentialSampler, WeightedRandomSampler

        from epilepsy.training import build_target_adaptive_loaders

        chronological, corpus = target_adaptive_fixture()
        folds = build_target_adaptive_folds(chronological, corpus)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            chronological_path = save_window_index(
                chronological, root / "chronological.json"
            )
            corpus_path = save_window_index(corpus, root / "corpus.json")
            folds_path = save_target_adaptive_folds(folds, root / "folds.json")
            config = {
                "dataset": {
                    "root": str(root),
                    "chronological_window_index_path": str(chronological_path),
                    "window_index_path": str(corpus_path),
                    "folds_path": str(folds_path),
                },
                "training": {
                    "balanced_sampling": True,
                    "target_batch_fraction": 0.5,
                    "preload_in_memory": False,
                },
            }
            loaders = build_target_adaptive_loaders(
                config, "chb01", 0, batch_size=4, num_workers=0
            )

        self.assertIsInstance(loaders["source_selection"].sampler, WeightedRandomSampler)
        self.assertIsInstance(loaders["adaptation_refit"].sampler, WeightedRandomSampler)
        self.assertIsInstance(loaders["target_validation"].sampler, SequentialSampler)
        self.assertIsInstance(loaders["test"].sampler, SequentialSampler)
        self.assertIn("source_selection_stats", loaders)
        self.assertIn("adaptation_refit_stats", loaders)


if __name__ == "__main__":
    unittest.main()
