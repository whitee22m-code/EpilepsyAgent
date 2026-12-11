from __future__ import annotations

import os
import tempfile
import unittest
from array import array
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from epilepsy.data import (
    CHBMITWindowDataset,
    STANDARD_18_BIPOLAR_CHANNELS,
    WindowReference,
    PredictionProtocol,
    audit_patient_split_class_coverage,
    assign_patient_splits,
    compare_summary_and_sidecar,
    build_window_index,
    normalize_channel_label,
    parse_seizure_sidecar,
    parse_summary,
    read_edf_header,
    read_edf_window,
    read_preprocessed_edf_window,
    select_standard_channels,
)


REAL_ROOT = Path(os.environ.get("CHBMIT_ROOT", "data/chbmit")).expanduser()


def _field(value: object, width: int) -> bytes:
    encoded = str(value).encode("ascii")
    if len(encoded) > width:
        raise ValueError(value)
    return encoded.ljust(width)


def _write_synthetic_edf(
    path: Path,
    labels: tuple[str, ...],
    records: int = 4,
    samples_per_record: int = 4,
) -> None:
    signals = len(labels)
    header_bytes = 256 + signals * 256
    fixed = b"".join(
        (
            _field("0", 8),
            _field("patient", 80),
            _field("recording", 80),
            _field("01.01.24", 8),
            _field("00.00.00", 8),
            _field(header_bytes, 8),
            _field("", 44),
            _field(records, 8),
            _field("1", 8),
            _field(signals, 4),
        )
    )
    signal_header = b"".join(_field(item, 16) for item in labels)
    signal_header += b"".join(_field("", 80) for _ in labels)
    signal_header += b"".join(_field("uV", 8) for _ in labels)
    signal_header += b"".join(_field("-100", 8) for _ in labels)
    signal_header += b"".join(_field("100", 8) for _ in labels)
    signal_header += b"".join(_field("-100", 8) for _ in labels)
    signal_header += b"".join(_field("100", 8) for _ in labels)
    signal_header += b"".join(_field("", 80) for _ in labels)
    signal_header += b"".join(_field(samples_per_record, 8) for _ in labels)
    signal_header += b"".join(_field("", 32) for _ in labels)
    chunks = [fixed, signal_header]
    for record in range(records):
        for signal in range(signals):
            values = array("h", [record * 10 + signal] * samples_per_record)
            chunks.append(values.tobytes())
    path.write_bytes(b"".join(chunks))


def _synthetic_manifest() -> dict:
    records = []
    for index in range(25):
        start = index * 3600.0
        records.append(
            {
                "record_id": f"p01_{index:02d}",
                "patient_id": "p01",
                "case_id": "p01",
                "relative_path": f"p01/p01_{index:02d}.edf",
                "included": True,
                "timeline_start_seconds": start,
                "timeline_end_seconds": start + 3600.0,
                "sample_rate_hz": 256.0,
                "annotation": {"seizures": []},
            }
        )
    onsets = [18_000.0, 36_000.0, 54_000.0]
    seizures = []
    for index, onset in enumerate(onsets):
        record = records[int(onset // 3600)]
        seizure_id = f"s{index}"
        seizure = {
            "seizure_id": seizure_id,
            "patient_id": "p01",
            "case_id": "p01",
            "record_id": record["record_id"],
            "relative_path": record["relative_path"],
            "record_included": True,
            "annotation_verified": True,
            "onset_timeline_seconds": onset,
            "end_timeline_seconds": onset + 60.0,
        }
        seizures.append(seizure)
        record["annotation"]["seizures"].append(
            {
                "seizure_id": seizure_id,
                "start_seconds": onset - record["timeline_start_seconds"],
                "end_seconds": onset + 60.0 - record["timeline_start_seconds"],
            }
        )
    return {
        "schema_version": "chbmit-manifest-v1",
        "dataset": {"root": "/unused"},
        "statistics": {},
        "records": records,
        "seizures": seizures,
    }


class ChannelTests(unittest.TestCase):
    def test_chb01_and_chb21_have_distinct_cases_and_shared_subject(self) -> None:
        from epilepsy.data.manifest import _patient_id, subject_id_for_case

        self.assertEqual(_patient_id("chb01"), "chb01")
        self.assertEqual(_patient_id("chb21"), "chb21")
        self.assertEqual(subject_id_for_case("chb01"), "chb01_chb21")
        self.assertEqual(subject_id_for_case("chb21"), "chb01_chb21")
        self.assertEqual(subject_id_for_case("chb04"), "chb04")

    def test_chb01_and_chb21_remain_distinct_case_level_patient_ids(self) -> None:
        from epilepsy.data.manifest import _patient_id

        self.assertEqual(_patient_id("chb01"), "chb01")
        self.assertEqual(_patient_id("chb21"), "chb21")

    def test_channel_normalization_and_ordered_selection(self) -> None:
        labels = [f"EEG {item}-REF" for item in STANDARD_18_BIPOLAR_CHANNELS]
        labels += ["T8-P8", "ECG"]
        selection = select_standard_channels(labels)
        self.assertTrue(selection.is_complete)
        self.assertEqual(selection.selected_indices, tuple(range(18)))
        self.assertEqual(normalize_channel_label(" EEG Fp1-F7-REF "), "FP1-F7")
        self.assertEqual(selection.duplicate_channels["T8-P8"], (14, 18))

    def test_missing_core_channel_is_visible(self) -> None:
        selection = select_standard_channels(STANDARD_18_BIPOLAR_CHANNELS[:-1])
        self.assertFalse(selection.is_complete)
        self.assertEqual(selection.missing_channels, ("CZ-PZ",))


class AnnotationTests(unittest.TestCase):
    @unittest.skipUnless(REAL_ROOT.is_dir(), "CHB-MIT fixture is unavailable")
    def test_real_wfdb_sidecar_has_exact_chb01_03_times(self) -> None:
        result = parse_seizure_sidecar(REAL_ROOT / "chb01/chb01_03.edf.seizures")
        self.assertEqual(result.time_resolution_hz, 256.0)
        self.assertTrue(result.ok)
        self.assertEqual(
            [(item.start_seconds, item.end_seconds) for item in result.annotations],
            [(2996.0, 3036.0)],
        )

    def test_summary_parser_handles_unnumbered_repeated_seizures(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.txt"
            path.write_text(
                "\n".join(
                    (
                        "Data Sampling Rate: 256 Hz",
                        "File Name: chb24_01.edf",
                        "Number of Seizures in File: 2",
                        "Seizure Start Time: 480 seconds",
                        "Seizure End Time: 505 seconds",
                        "Seizure Start Time: 2451 seconds",
                        "Seizure End Time: 2476 seconds",
                    )
                )
            )
            parsed = parse_summary(path)
        self.assertEqual(parsed["sampling_rate_hz"], 256.0)
        self.assertEqual(len(parsed["records"]["chb24_01.edf"]["seizures"]), 2)

    @unittest.skipUnless(REAL_ROOT.is_dir(), "CHB-MIT fixture is unavailable")
    def test_known_chb07_records_index_error_does_not_override_annotations(self) -> None:
        summary = parse_summary(REAL_ROOT / "chb07/chb07-summary.txt")["records"]
        positive = summary["chb07_19.edf"]["seizures"]
        positive_sidecar = parse_seizure_sidecar(
            REAL_ROOT / "chb07/chb07_19.edf.seizures"
        )
        matches, warnings = compare_summary_and_sidecar(positive, positive_sidecar)
        self.assertTrue(matches)
        self.assertEqual(warnings, [])
        self.assertEqual(len(positive), 1)
        self.assertEqual(summary["chb07_18.edf"]["seizures"], [])
        seizure_index = set(
            (REAL_ROOT / "RECORDS-WITH-SEIZURES").read_text().splitlines()
        )
        self.assertIn("chb07/chb07_18.edf", seizure_index)
        self.assertNotIn("chb07/chb07_19.edf", seizure_index)


class EDFTests(unittest.TestCase):
    def test_header_and_lazy_window_reader_preserve_channel_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.edf"
            _write_synthetic_edf(path, STANDARD_18_BIPOLAR_CHANNELS)
            header = read_edf_header(path)
            self.assertEqual(header.duration_seconds, 4.0)
            self.assertEqual(header.sampling_rates_hz[0], 4.0)
            window = read_edf_window(path, start_seconds=1.0, duration_seconds=2.0)
        self.assertEqual(window.metadata["sample_count"], 8)
        self.assertEqual(window.metadata["channel_names"], list(STANDARD_18_BIPOLAR_CHANNELS))
        self.assertEqual(window.metadata["reader_backend"], "numpy_vectorized")
        self.assertEqual(float(window.data[0][0]), 10.0)
        self.assertEqual(float(window.data[17][-1]), 37.0)

    def test_window_reader_refuses_record_boundary_crossing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.edf"
            _write_synthetic_edf(path, STANDARD_18_BIPOLAR_CHANNELS)
            with self.assertRaises(ValueError):
                read_edf_window(path, start_seconds=3.0, duration_seconds=2.0)

    def test_window_reader_is_safe_for_concurrent_same_file_reads(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.edf"
            _write_synthetic_edf(path, STANDARD_18_BIPOLAR_CHANNELS)
            with ThreadPoolExecutor(max_workers=4) as executor:
                windows = list(
                    executor.map(
                        lambda _: read_edf_window(
                            path, start_seconds=1.0, duration_seconds=2.0
                        ),
                        range(8),
                    )
                )

        self.assertEqual(len(windows), 8)
        self.assertTrue(all(float(window.data[0][0]) == 10.0 for window in windows))

    def test_record_grouped_preprocessing_matches_individual_windows(self) -> None:
        import numpy as np

        from epilepsy.data.preprocessing import read_preprocessed_edf_windows

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.edf"
            _write_synthetic_edf(
                path,
                STANDARD_18_BIPOLAR_CHANNELS,
                records=70,
                samples_per_record=256,
            )
            requests = ((0.0, 30.0), (20.0, 30.0), (40.0, 30.0))
            grouped = read_preprocessed_edf_windows(path, requests)
            cached = read_preprocessed_edf_windows(path, requests)
            individual = tuple(
                read_preprocessed_edf_window(path, start, duration)
                for start, duration in requests
            )

        self.assertEqual(len(grouped), 3)
        self.assertTrue(cached[0].metadata["preprocessing"]["record_cache_hit"])
        for grouped_window, individual_window in zip(grouped, individual):
            self.assertTrue(
                np.allclose(grouped_window.data, individual_window.data, atol=1e-5)
            )
            self.assertTrue(
                grouped_window.metadata["preprocessing"]["record_grouped_read"]
            )
        overlap_samples = 10 * 256
        self.assertTrue(
            np.array_equal(
                grouped[0].data[:, -overlap_samples:],
                grouped[1].data[:, :overlap_samples],
            )
        )

    @unittest.skipUnless(REAL_ROOT.is_dir(), "CHB-MIT fixture is unavailable")
    def test_shared_preprocessed_reader_records_filter_and_edge_handling(self) -> None:
        try:
            import numpy as np
            import scipy  # noqa: F401
        except ImportError:
            self.skipTest("numpy/scipy are unavailable")
        window = read_preprocessed_edf_window(
            REAL_ROOT / "chb01/chb01_01.edf", start_seconds=0.0, duration_seconds=30.0
        )
        self.assertEqual(np.asarray(window.data).shape, (18, 7680))
        preprocessing = window.metadata["preprocessing"]
        self.assertEqual(preprocessing["low_hz"], 0.5)
        self.assertEqual(preprocessing["high_hz"], 45.0)
        self.assertTrue(preprocessing["zero_phase"])
        self.assertEqual(preprocessing["left_reflect_padding_samples"], 2560)


class SplitAndWindowTests(unittest.TestCase):
    def test_patient_build_report_exposes_eligibility_and_inventory(self) -> None:
        from scripts.build_chbmit_manifest import _build_report

        manifest = assign_patient_splits(_synthetic_manifest())
        index = build_window_index(manifest)
        report = _build_report(manifest, index, protocol_role="primary")

        self.assertEqual(report["protocol_role"], "primary")
        self.assertEqual(report["eligible_patient_count"], 1)
        self.assertEqual(report["excluded_patients"], [])
        self.assertIn("p01", report["patient_statistics"])

    def test_class_coverage_audit_rejects_single_class_split(self) -> None:
        windows = []
        for split in ("train", "validation", "test"):
            for label in ((0, 1) if split != "validation" else (1,)):
                windows.append(
                    WindowReference(
                        window_id=f"p:{split}:{label}",
                        patient_id="p",
                        case_id="p",
                        subject_id="p",
                        record_id="r",
                        relative_path="p/r.edf",
                        split=split,
                        label=label,
                        label_name="preictal" if label else "interictal",
                        start_seconds=0.0,
                        end_seconds=30.0,
                        timeline_start_seconds=0.0,
                        timeline_end_seconds=30.0,
                        start_sample=0,
                        end_sample=7680,
                        sample_rate_hz=256.0,
                        cluster_id="c",
                        seizure_id="s" if label else "",
                        seizure_onset_seconds=2100.0 if label else None,
                    )
                )
        audit = audit_patient_split_class_coverage(windows)["p"]
        self.assertFalse(audit["eligible"])
        self.assertEqual(audit["missing_labels_by_split"]["validation"], ["interictal"])

    def test_three_clusters_are_chronological_and_never_mixed(self) -> None:
        manifest = assign_patient_splits(_synthetic_manifest())
        clusters = manifest["seizure_clusters"]
        self.assertEqual([item["split"] for item in clusters], ["train", "validation", "test"])
        self.assertTrue(manifest["patient_splits"][0]["evaluation_eligible"])
        for cluster in clusters:
            assigned = {
                item["split"]
                for item in manifest["seizures"]
                if item["cluster_id"] == cluster["cluster_id"]
            }
            self.assertEqual(assigned, {cluster["split"]})

    def test_close_seizures_share_one_cluster(self) -> None:
        manifest = _synthetic_manifest()
        second = dict(manifest["seizures"][0])
        second.update(
            seizure_id="s0b",
            onset_timeline_seconds=20_000.0,
            end_timeline_seconds=20_030.0,
        )
        manifest["seizures"].insert(1, second)
        assigned = assign_patient_splits(manifest)
        self.assertEqual(assigned["seizure_clusters"][0]["seizure_count"], 2)
        self.assertEqual(
            assigned["seizures"][0]["cluster_id"],
            assigned["seizures"][1]["cluster_id"],
        )

    def test_window_index_stays_inside_records_and_splits(self) -> None:
        manifest = assign_patient_splits(_synthetic_manifest())
        index = build_window_index(manifest, require_complete_class_coverage=False)
        self.assertGreater(index["statistics"]["window_count"], 0)
        split_by_cluster = {
            item["cluster_id"]: item["split"] for item in manifest["seizure_clusters"]
        }
        for window in index["windows"]:
            self.assertGreaterEqual(window["start_seconds"], 0)
            self.assertLessEqual(window["end_seconds"], 3600.0)
            self.assertEqual(window["end_seconds"] - window["start_seconds"], 30.0)
            if window["label"] == 1:
                self.assertEqual(window["split"], split_by_cluster[window["cluster_id"]])

    def test_patient_index_reports_complete_patient_inventory(self) -> None:
        manifest = assign_patient_splits(_synthetic_manifest())
        index = build_window_index(manifest, require_complete_class_coverage=False)

        row = index["statistics"]["patient_statistics"]["p01"]
        self.assertEqual(row["seizure_count"], 3)
        self.assertEqual(row["cluster_count"], 3)
        self.assertEqual(row["eligible_prediction_event_count"], 3)
        self.assertEqual(
            row["window_count"], row["interictal_windows"] + row["preictal_windows"]
        )
        self.assertTrue(
            {"train", "validation", "test"}.issubset(row["split_label_counts"])
        )

    def test_window_index_excludes_patient_with_single_class_split(self) -> None:
        strict_protocol = PredictionProtocol(
            interictal_guard_seconds=14400.0,
            postictal_guard_seconds=14400.0,
            cluster_gap_seconds=14400.0,
        )
        manifest = assign_patient_splits(_synthetic_manifest(), strict_protocol)
        index = build_window_index(manifest, strict_protocol)
        self.assertEqual(index["statistics"]["window_count"], 0)
        self.assertEqual(index["statistics"]["class_coverage_eligible_patient_count"], 0)
        self.assertEqual(index["statistics"]["class_coverage_excluded_patient_count"], 1)

    def test_incomplete_patient_is_not_indexed_by_default(self) -> None:
        manifest = _synthetic_manifest()
        manifest["seizures"] = manifest["seizures"][:2]
        assigned = assign_patient_splits(manifest)
        self.assertFalse(assigned["patient_splits"][0]["evaluation_eligible"])
        index = build_window_index(assigned)
        self.assertEqual(index["statistics"]["window_count"], 0)

    def test_dataset_reader_is_lazy_and_exposes_training_contract(self) -> None:
        reference = {
            "window_id": "x",
            "patient_id": "p",
            "case_id": "c",
            "record_id": "r",
            "relative_path": "c/r.edf",
            "split": "train",
            "label": 1,
            "label_name": "preictal",
            "start_seconds": 0.0,
            "end_seconds": 30.0,
            "timeline_start_seconds": 10.0,
            "timeline_end_seconds": 40.0,
            "start_sample": 0,
            "end_sample": 7680,
            "sample_rate_hz": 256.0,
            "cluster_id": "cluster",
            "seizure_id": "seizure",
            "seizure_onset_seconds": 2110.0,
        }
        calls = []

        def reader(**kwargs):
            calls.append(kwargs)
            return type("Window", (), {"data": ((1.0,),) * 18, "metadata": {"filtered": True}})()

        with tempfile.TemporaryDirectory() as directory:
            dataset = CHBMITWindowDataset(directory, [reference], reader=reader)
            self.assertEqual(calls, [])
            item = dataset[0]
        self.assertEqual(len(calls), 1)
        self.assertEqual(set(item), {"raw", "label", "channel_mask", "metadata"})
        self.assertEqual(item["metadata"]["patient_id"], "p")
        self.assertEqual(item["label"], 1)

    def test_dataset_preload_reads_each_window_only_once(self) -> None:
        references = []
        for index in range(3):
            references.append(
                {
                    "window_id": f"x{index}",
                    "patient_id": "p",
                    "case_id": "c",
                    "record_id": "r",
                    "relative_path": "c/r.edf",
                    "split": "train",
                    "label": index % 2,
                    "label_name": "preictal" if index % 2 else "interictal",
                    "start_seconds": float(index * 30),
                    "end_seconds": float((index + 1) * 30),
                    "timeline_start_seconds": float(index * 30),
                    "timeline_end_seconds": float((index + 1) * 30),
                    "start_sample": index * 7680,
                    "end_sample": (index + 1) * 7680,
                    "sample_rate_hz": 256.0,
                    "cluster_id": "cluster",
                    "seizure_id": "seizure" if index % 2 else "",
                    "seizure_onset_seconds": 2110.0 if index % 2 else None,
                }
            )
        calls = []

        def reader(**kwargs):
            calls.append(kwargs["start_seconds"])
            return type(
                "Window",
                (),
                {"data": ((kwargs["start_seconds"],),) * 18, "metadata": {}},
            )()

        with tempfile.TemporaryDirectory() as directory:
            dataset = CHBMITWindowDataset(directory, references, reader=reader)
            progress = []
            dataset.preload(
                max_workers=2,
                progress=lambda done, total: progress.append((done, total)),
            )
            first = dataset[0]
            again = dataset[0]
        self.assertTrue(dataset.is_preloaded)
        self.assertEqual(sorted(calls), [0.0, 30.0, 60.0])
        self.assertEqual(len(calls), 3)
        self.assertEqual(progress[-1], (3, 3))
        self.assertEqual(first["raw"], again["raw"])

    def test_default_preload_groups_windows_from_the_same_edf_record(self) -> None:
        references = []
        for index, start in enumerate((0.0, 30.0)):
            references.append(
                {
                    "window_id": f"x{index}",
                    "patient_id": "p",
                    "case_id": "p",
                    "record_id": "r",
                    "relative_path": "p/r.edf",
                    "split": "train",
                    "label": index,
                    "label_name": "preictal" if index else "interictal",
                    "start_seconds": start,
                    "end_seconds": start + 30.0,
                    "timeline_start_seconds": start,
                    "timeline_end_seconds": start + 30.0,
                    "start_sample": round(start * 256),
                    "end_sample": round((start + 30.0) * 256),
                    "sample_rate_hz": 256.0,
                    "cluster_id": "cluster",
                    "seizure_id": "seizure" if index else "",
                    "seizure_onset_seconds": 65.0 if index else None,
                }
            )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "p").mkdir()
            _write_synthetic_edf(
                root / "p/r.edf",
                STANDARD_18_BIPOLAR_CHANNELS,
                records=70,
                samples_per_record=256,
            )
            dataset = CHBMITWindowDataset(root, references)
            dataset.preload(max_workers=2)
            first = dataset[0]
            second = dataset[1]

        self.assertTrue(first["metadata"]["reader"]["preprocessing"]["record_grouped_read"])
        self.assertTrue(second["metadata"]["reader"]["preprocessing"]["record_grouped_read"])


if __name__ == "__main__":
    unittest.main()
