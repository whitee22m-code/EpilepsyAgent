from __future__ import annotations

import unittest
import json
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory

from epilepsy.data import (
    PredictionProtocol,
    assign_patient_splits,
    build_loso_datasets,
    build_loso_folds,
    build_loso_window_index,
    save_loso_folds,
    save_window_index,
)
from tests.test_chbmit_data import _synthetic_manifest


def _fold_fixture() -> dict:
    windows = []
    cases = {
        "p0": ("case0",),
        "p1": ("case1",),
        "p2": ("case2",),
        "p3": ("case3",),
    }
    for patient_id, case_ids in cases.items():
        for label in (0, 1):
            windows.append(
                {
                    "window_id": f"{patient_id}:{label}",
                    "patient_id": patient_id,
                    "case_id": case_ids[label % len(case_ids)],
                    "subject_id": patient_id,
                    "record_id": f"{patient_id}-record",
                    "relative_path": f"{case_ids[0]}/record.edf",
                    "split": "corpus",
                    "label": label,
                    "label_name": "preictal" if label else "interictal",
                    "start_seconds": float(label * 30),
                    "end_seconds": float((label + 1) * 30),
                    "timeline_start_seconds": float(label * 30),
                    "timeline_end_seconds": float((label + 1) * 30),
                    "start_sample": label * 7680,
                    "end_sample": (label + 1) * 7680,
                    "sample_rate_hz": 256.0,
                    "cluster_id": f"{patient_id}-cluster",
                    "seizure_id": f"{patient_id}-seizure" if label else "",
                    "seizure_onset_seconds": 2100.0 if label else None,
                }
            )
    return {"schema_version": "chbmit-loso-window-index-v1", "windows": windows}


def _case_24_fixture() -> dict:
    windows = []
    for number in range(1, 25):
        case_id = f"chb{number:02d}"
        subject_id = "chb01_chb21" if number in {1, 21} else case_id
        for label in (0, 1):
            windows.append(
                {
                    "window_id": f"{case_id}:{label}",
                    "patient_id": case_id,
                    "case_id": case_id,
                    "subject_id": subject_id,
                    "record_id": f"{case_id}-record",
                    "relative_path": f"{case_id}/record.edf",
                    "split": "corpus",
                    "label": label,
                    "label_name": "preictal" if label else "interictal",
                    "start_seconds": float(label * 30),
                    "end_seconds": float((label + 1) * 30),
                    "timeline_start_seconds": float(label * 30),
                    "timeline_end_seconds": float((label + 1) * 30),
                    "start_sample": label * 7680,
                    "end_sample": (label + 1) * 7680,
                    "sample_rate_hz": 256.0,
                    "cluster_id": f"{case_id}-cluster",
                    "seizure_id": f"{case_id}-seizure" if label else "",
                    "seizure_onset_seconds": 2100.0 if label else None,
                }
            )
    return {"schema_version": "chbmit-loso-window-index-v1", "windows": windows}


class LOSOFoldTests(unittest.TestCase):
    def test_chb01_and_chb21_are_separate_case_id_loso_targets(self) -> None:
        payload = build_loso_folds(_case_24_fixture(), validation_case_count=2)

        self.assertEqual(payload["protocol"], "case_id_loso")
        self.assertEqual(payload["identity_unit"], "recording_case")
        self.assertEqual(payload["case_count"], 24)
        self.assertEqual(len(payload["folds"]), 24)
        self.assertEqual(payload["folds"][0]["test_cases"], ["chb01"])
        self.assertEqual(payload["folds"][20]["test_cases"], ["chb21"])
        self.assertEqual(payload["case_subject_aliases"]["chb01"], "chb01_chb21")
        self.assertEqual(payload["case_subject_aliases"]["chb21"], "chb01_chb21")
        self.assertEqual(
            {fold["test_case_id"] for fold in payload["folds"]},
            {f"chb{number:02d}" for number in range(1, 25)},
        )

    def test_legacy_biological_subject_fold_schema_is_rejected(self) -> None:
        from epilepsy.data import validate_loso_folds

        with self.assertRaisesRegex(ValueError, "Unsupported LOSO fold schema"):
            validate_loso_folds(
                {"schema_version": "chbmit-subject-loso-folds-v1", "folds": []}
            )

    def test_loso_build_report_enforces_expected_case_count(self) -> None:
        from scripts.build_chbmit_loso import _build_report

        index = _fold_fixture()
        folds = build_loso_folds(index, validation_case_count=2)
        report = _build_report(
            index,
            folds,
            protocol_role="primary",
            expected_case_count=4,
        )
        self.assertEqual(report["protocol_role"], "primary")
        self.assertEqual(report["expected_case_count"], 4)
        self.assertEqual(report["actual_case_count"], 4)
        self.assertEqual(
            report["case_label_coverage"], folds["case_label_coverage"]
        )
        with self.assertRaisesRegex(ValueError, "expected 5.*found 4"):
            _build_report(
                index,
                folds,
                protocol_role="primary",
                expected_case_count=5,
            )

    def test_folds_leave_each_case_out_once_without_overlap(self) -> None:
        payload = build_loso_folds(_fold_fixture(), validation_case_count=2)

        self.assertEqual(payload["case_count"], 4)
        self.assertEqual(len(payload["folds"]), 4)
        self.assertEqual(payload["folds"][0]["test_cases"], ["case0"])
        self.assertEqual(payload["folds"][0]["validation_cases"], ["case1", "case2"])
        self.assertEqual(payload["folds"][0]["train_cases"], ["case3"])

        test_counts = {case_id: 0 for case_id in ("case0", "case1", "case2", "case3")}
        validation_counts = dict(test_counts)
        for fold in payload["folds"]:
            split_sets = [
                set(fold["train_cases"]),
                set(fold["validation_cases"]),
                set(fold["test_cases"]),
            ]
            self.assertEqual(set.union(*split_sets), set(test_counts))
            self.assertFalse(split_sets[0] & split_sets[1])
            self.assertFalse(split_sets[0] & split_sets[2])
            self.assertFalse(split_sets[1] & split_sets[2])
            test_counts[fold["test_cases"][0]] += 1
            for case_id in fold["validation_cases"]:
                validation_counts[case_id] += 1

        self.assertEqual(set(test_counts.values()), {1})
        self.assertEqual(set(validation_counts.values()), {2})

    def test_fold_builder_retains_case_without_both_test_labels(self) -> None:
        fixture = _fold_fixture()
        fixture["windows"] = [
            window
            for window in fixture["windows"]
            if not (window["patient_id"] == "p3" and window["label"] == 0)
        ]

        folds = build_loso_folds(fixture, validation_case_count=2)

        self.assertIn("case3", folds["cases"])
        self.assertEqual(folds["case_label_coverage"]["case3"]["missing_labels"], [0])
        self.assertEqual(folds["folds"][3]["test_cases"], ["case3"])
        self.assertEqual(
            folds["folds"][3]["statistics"]["test"]["interictal_windows"], 0
        )


class LOSOWindowTests(unittest.TestCase):
    def test_single_class_subject_is_retained_with_explicit_coverage_status(self) -> None:
        manifest = _synthetic_manifest()
        manifest["seizures"] = manifest["seizures"][:1]
        manifest["records"] = manifest["records"][4:6]

        index = build_loso_window_index(manifest)

        self.assertIn("p01", index["statistics"]["subject_label_counts"])
        coverage = index["statistics"]["subject_label_coverage"]["p01"]
        self.assertFalse(coverage["both_labels"])
        self.assertEqual(coverage["missing_labels"], [0])

    def test_single_cluster_subject_contributes_both_labels_to_corpus(self) -> None:
        manifest = _synthetic_manifest()
        manifest["seizures"] = manifest["seizures"][:1]
        assigned = assign_patient_splits(manifest)
        self.assertFalse(assigned["patient_splits"][0]["evaluation_eligible"])

        index = build_loso_window_index(assigned)

        self.assertEqual(index["statistics"]["subject_count"], 1)
        self.assertEqual(index["statistics"]["case_count"], 1)
        self.assertEqual(
            set(index["statistics"]["subject_label_counts"]["p01"]),
            {"interictal", "preictal", "total"},
        )
        self.assertGreater(
            index["statistics"]["subject_label_counts"]["p01"]["interictal"], 0
        )
        self.assertGreater(
            index["statistics"]["subject_label_counts"]["p01"]["preictal"], 0
        )
        self.assertEqual({window["split"] for window in index["windows"]}, {"corpus"})
        for window in index["windows"]:
            self.assertGreaterEqual(window["start_seconds"], 0.0)
            self.assertLessEqual(window["end_seconds"], 3600.0)
            self.assertEqual(window["end_seconds"] - window["start_seconds"], 30.0)

    def test_loso_index_reports_complete_patient_inventory(self) -> None:
        manifest = assign_patient_splits(_synthetic_manifest())
        index = build_loso_window_index(manifest)

        row = index["statistics"]["patient_statistics"]["p01"]
        self.assertEqual(row["seizure_count"], 3)
        self.assertEqual(row["cluster_count"], 3)
        self.assertEqual(row["eligible_prediction_event_count"], 3)
        self.assertEqual(
            row["window_count"], row["interictal_windows"] + row["preictal_windows"]
        )
        self.assertEqual({window["split"] for window in index["windows"]}, {"corpus"})

    def test_corpus_does_not_depend_on_patient_specific_cluster_split(self) -> None:
        assigned = assign_patient_splits(_synthetic_manifest())
        first = build_loso_window_index(assigned)
        for cluster in assigned["seizure_clusters"]:
            cluster["split"] = None

        second = build_loso_window_index(assigned)

        self.assertEqual(
            [window["window_id"] for window in first["windows"]],
            [window["window_id"] for window in second["windows"]],
        )

    def test_corpus_recomputes_stale_clusters_for_requested_protocol(self) -> None:
        manifest = _synthetic_manifest()
        manifest["seizures"][1]["onset_timeline_seconds"] = 33_060.0
        manifest["seizures"][1]["end_timeline_seconds"] = 33_120.0
        stale = assign_patient_splits(
            manifest,
            PredictionProtocol(
                interictal_guard_seconds=14400.0,
                postictal_guard_seconds=14400.0,
                cluster_gap_seconds=14400.0,
            ),
        )
        self.assertEqual(
            sum(cluster["eligible_for_prediction"] for cluster in stale["seizure_clusters"]),
            2,
        )
        requested = PredictionProtocol(
            interictal_guard_seconds=7200.0,
            postictal_guard_seconds=7200.0,
            cluster_gap_seconds=7200.0,
        )

        index = build_loso_window_index(stale, requested)

        self.assertEqual(
            index["statistics"]["subject_label_counts"]["p01"]["preictal"],
            180,
        )


class LOSODatasetTests(unittest.TestCase):
    def test_fold_dataset_allows_single_class_loso_test_subject(self) -> None:
        index = _fold_fixture()
        index["windows"] = [
            window
            for window in index["windows"]
            if not (window["patient_id"] == "p3" and window["label"] == 0)
        ]
        folds = build_loso_folds(index, validation_case_count=2)

        datasets = build_loso_datasets(
            "/unused", index, folds, fold_index=3, test_case_id="case3"
        )

        self.assertEqual({window.label for window in datasets["test"].windows}, {1})
        self.assertEqual({window.label for window in datasets["train"].windows}, {0, 1})
        self.assertEqual(
            {window.label for window in datasets["validation"].windows}, {0, 1}
        )

    def test_fold_datasets_materialize_complete_subject_splits(self) -> None:
        index = _fold_fixture()
        folds = build_loso_folds(index, validation_case_count=2)

        datasets = build_loso_datasets(
            "/unused",
            index,
            folds,
            fold_index=0,
            test_case_id="case0",
        )

        expected = {
            "train": {"case3"},
            "validation": {"case1", "case2"},
            "test": {"case0"},
        }
        for split, case_ids in expected.items():
            self.assertEqual(
                {window.case_id for window in datasets[split].windows}, case_ids
            )
            self.assertEqual({window.split for window in datasets[split].windows}, {split})

    def test_fold_datasets_reject_mismatched_test_subject(self) -> None:
        index = _fold_fixture()
        folds = build_loso_folds(index, validation_case_count=2)

        with self.assertRaisesRegex(ValueError, "fold 0.*case0"):
            build_loso_datasets(
                "/unused",
                index,
                folds,
                fold_index=0,
                test_case_id="case2",
            )

    def test_loso_loaders_balance_only_training_subjects(self) -> None:
        from torch.utils.data import SequentialSampler, WeightedRandomSampler

        from epilepsy.training import build_loso_loaders

        index = _fold_fixture()
        folds = build_loso_folds(index, validation_case_count=2)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            windows_path = save_window_index(index, root / "windows.json")
            folds_path = save_loso_folds(folds, root / "folds.json")
            config = {
                "dataset": {
                    "root": str(root),
                    "window_index_path": str(windows_path),
                    "folds_path": str(folds_path),
                },
                "training": {
                    "seed": 7,
                    "balanced_sampling": True,
                    "preload_in_memory": False,
                    "pin_memory": False,
                },
            }

            loaders = build_loso_loaders(
                config,
                patient_id="case0",
                fold_index=0,
                batch_size=2,
                num_workers=0,
            )

        self.assertIsInstance(loaders["train"].sampler, WeightedRandomSampler)
        self.assertIsInstance(loaders["validation"].sampler, SequentialSampler)
        self.assertIsInstance(loaders["test"].sampler, SequentialSampler)
        self.assertEqual(
            {window.case_id for window in loaders["train"].dataset.windows}, {"case3"}
        )
        self.assertEqual(
            {window.case_id for window in loaders["validation"].dataset.windows},
            {"case1", "case2"},
        )
        self.assertEqual(
            {window.case_id for window in loaders["test"].dataset.windows}, {"case0"}
        )

    def test_loso_loaders_allow_single_class_test_subject(self) -> None:
        from torch.utils.data import SequentialSampler

        from epilepsy.training import build_loso_loaders

        index = _fold_fixture()
        index["windows"] = [
            window
            for window in index["windows"]
            if not (window["patient_id"] == "p3" and window["label"] == 0)
        ]
        folds = build_loso_folds(index, validation_case_count=2)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            windows_path = save_window_index(index, root / "windows.json")
            folds_path = save_loso_folds(folds, root / "folds.json")
            config = {
                "dataset": {
                    "root": str(root),
                    "window_index_path": str(windows_path),
                    "folds_path": str(folds_path),
                },
                "training": {"balanced_sampling": True},
            }

            loaders = build_loso_loaders(
                config,
                patient_id="case3",
                fold_index=3,
                batch_size=2,
                num_workers=0,
            )

        self.assertIsInstance(loaders["test"].sampler, SequentialSampler)
        self.assertEqual(
            {window.label for window in loaders["test"].dataset.windows}, {1}
        )


class LOSOTrainingCLITests(unittest.TestCase):
    def test_all_folds_resolves_each_test_subject_with_its_fold_index(self) -> None:
        from train import _resolve_training_targets

        folds = build_loso_folds(_fold_fixture(), validation_case_count=2)
        with TemporaryDirectory() as directory:
            folds_path = save_loso_folds(folds, Path(directory) / "folds.json")
            config = {"dataset": {"folds_path": str(folds_path)}}
            targets = _resolve_training_targets(
                Namespace(patient=None, all_folds=True, fold_index=0), config
            )

        self.assertEqual(
            targets,
            [("case0", 0), ("case1", 1), ("case2", 2), ("case3", 3)],
        )

    def test_explicit_patients_keep_requested_fold_index(self) -> None:
        from train import _resolve_training_targets

        targets = _resolve_training_targets(
            Namespace(patient=["p2", "p3"], all_folds=False, fold_index=7), {}
        )

        self.assertEqual(targets, [("p2", 7), ("p3", 7)])


class LOSOProtocolConfigTests(unittest.TestCase):
    def test_primary_configs_share_the_approved_two_hour_protocol(self) -> None:
        from scripts.build_chbmit_loso import _protocol_from_config

        config_root = Path(__file__).parents[1] / "configs"
        for filename in ("epilepsy_config.json", "epilepsy_loso_config.json"):
            with self.subTest(filename=filename):
                config = json.loads(
                    (config_root / filename).read_text(encoding="utf-8")
                )
                protocol = _protocol_from_config(config)
                self.assertEqual(protocol.sop_seconds, 1800.0)
                self.assertEqual(protocol.sph_seconds, 300.0)
                self.assertEqual(protocol.window_seconds, 30.0)
                self.assertEqual(protocol.stride_seconds, 30.0)
                self.assertEqual(protocol.interictal_guard_seconds, 7200.0)
                self.assertEqual(protocol.postictal_guard_seconds, 7200.0)
                self.assertEqual(protocol.cluster_gap_seconds, 7200.0)
                if filename == "epilepsy_loso_config.json":
                    self.assertEqual(config["protocol"]["outer_fold_count"], 24)
                    self.assertEqual(
                        config["dataset"]["folds_path"],
                        "artifacts/chbmit_case_loso_folds_v2.json",
                    )
                    self.assertTrue(config["training"]["independent_experts"])

    def test_loso_preloads_each_fold_once_instead_of_rereading_every_epoch(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "epilepsy_loso_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))

        self.assertTrue(config["training"]["preload_in_memory"])
        self.assertGreaterEqual(config["training"]["preload_workers"], 8)

    def test_four_hour_robustness_config_has_isolated_artifact_paths(self) -> None:
        from scripts.build_chbmit_loso import (
            _artifact_paths_from_config,
            _protocol_from_config,
        )

        config_path = (
            Path(__file__).parents[1]
            / "configs"
            / "epilepsy_robustness_4h_config.json"
        )
        config = json.loads(config_path.read_text(encoding="utf-8"))
        protocol = _protocol_from_config(config)
        self.assertEqual(protocol.interictal_guard_seconds, 14400.0)
        self.assertEqual(protocol.postictal_guard_seconds, 14400.0)
        self.assertEqual(protocol.cluster_gap_seconds, 14400.0)
        self.assertEqual(config["protocol"]["outer_fold_count"], 24)
        self.assertIn("robustness_4h", config["dataset"]["window_index_path"])
        self.assertIn("robustness_4h", config["dataset"]["folds_path"])
        windows_path, folds_path = _artifact_paths_from_config(config, None, None)
        self.assertIn("robustness_4h", str(windows_path))
        self.assertIn("robustness_4h", str(folds_path))

    def test_explicit_artifact_paths_override_config(self) -> None:
        from scripts.build_chbmit_loso import _artifact_paths_from_config

        config = {
            "dataset": {
                "window_index_path": "artifacts/from-config-windows.json",
                "folds_path": "artifacts/from-config-folds.json",
            }
        }
        windows_path, folds_path = _artifact_paths_from_config(
            config,
            Path("explicit-windows.json"),
            Path("explicit-folds.json"),
        )

        self.assertEqual(windows_path, Path("explicit-windows.json"))
        self.assertEqual(folds_path, Path("explicit-folds.json"))


if __name__ == "__main__":
    unittest.main()
