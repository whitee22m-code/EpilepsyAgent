from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import torch

from epilepsy.features import RobustChannelNormalizer
from epilepsy.models import ModelConfig, build_model
from epilepsy.training import (
    AlarmPolicy,
    EventMetricAccumulator,
    FitConfig,
    LossConfig,
    binary_window_metrics,
    event_metrics_for_timeline,
    fit_model,
    fit_fixed_epochs,
    load_checkpoint,
    run_epoch,
    select_threshold,
    train_independent_fold,
    train_target_adaptive_fold,
)
from epilepsy.training.loaders import collate_window_batch
from train import _fit_config

from tests.test_models import tiny_config


def batch(labels=(0.0, 1.0), offset=0.0):
    size = len(labels)
    return {
        "raw": torch.randn(size, 4, 256) + offset,
        "label": torch.tensor(labels),
        "channel_mask": torch.ones(size, 4),
        "metadata": [
            {
                "patient_id": "p1",
                "timeline_start_seconds": index * 30.0,
                "timeline_end_seconds": (index + 1) * 30.0,
                "seizure_onset_seconds": 1000.0 if label else None,
            }
            for index, label in enumerate(labels)
        ],
    }


class CountingLoader:
    def __init__(self, batches):
        self.batches = batches
        self.iterations = 0

    def __iter__(self):
        self.iterations += 1
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


class TrainingEntrypointTests(unittest.TestCase):
    def test_fit_config_enables_progress_from_training_config(self) -> None:
        config = _fit_config(
            {"epochs": 2, "progress": True},
            stage="experts",
            epochs_key="expert_epochs",
        )

        self.assertTrue(config.progress)

    def test_fit_config_uses_stage_specific_epochs_and_metric_alias(self) -> None:
        config = _fit_config(
            {
                "epochs": 50,
                "expert_epochs": 3,
                "patience": 4,
                "selection_metric": "validation_auprc",
            },
            stage="experts",
            epochs_key="expert_epochs",
        )
        self.assertEqual(config.epochs, 3)
        self.assertEqual(config.patience, 4)
        self.assertEqual(config.selection_metric, "auprc")
        self.assertEqual(config.stage, "experts")


class MetricTests(unittest.TestCase):
    def test_threshold_selection_uses_f1_sensitivity_then_higher_threshold(self) -> None:
        threshold = select_threshold(
            [0, 0, 1, 1],
            [0.1, 0.4, 0.6, 0.9],
        )
        self.assertAlmostEqual(threshold, 0.6)

    def test_binary_metrics(self) -> None:
        metrics = binary_window_metrics([0, 0, 1, 1], [0.1, 0.8, 0.7, 0.9])
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["sensitivity"], 1.0)
        self.assertAlmostEqual(metrics["specificity"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 0.8)
        self.assertAlmostEqual(metrics["auroc"], 0.75)
        self.assertGreater(metrics["auprc"], 0.5)

    def test_auroc_ranking_and_ties(self) -> None:
        labels = [0, 0, 1, 1]
        cases = [
            ([0.1, 0.2, 0.8, 0.9], 1.0),
            ([0.8, 0.9, 0.1, 0.2], 0.0),
            ([0.5, 0.5, 0.5, 0.5], 0.5),
            ([0.1, 0.5, 0.5, 0.9], 0.875),
        ]
        for scores, expected in cases:
            with self.subTest(scores=scores):
                self.assertAlmostEqual(binary_window_metrics(labels, scores)["auroc"], expected)

    def test_single_class_ranking_metrics_are_undefined(self) -> None:
        for labels in ([1, 1], [0, 0]):
            with self.subTest(labels=labels):
                metrics = binary_window_metrics(labels, [0.2, 0.9])
                self.assertTrue(math.isnan(metrics["auroc"]))
                self.assertTrue(math.isnan(metrics["auprc"]))

    def test_event_alarm_refractory_and_warning_metrics(self) -> None:
        policy = AlarmPolicy(threshold=0.5, sph_seconds=300, sop_seconds=1800)
        metrics = event_metrics_for_timeline(
            decision_times_seconds=[0, 100, 2500],
            probabilities=[0.9, 0.8, 0.7],
            seizure_onsets_seconds=[1000],
            monitored_intervals=[(0, 3600)],
            policy=policy,
        )
        self.assertEqual(metrics["alarm_times_seconds"], [0.0, 2500.0])
        self.assertEqual(metrics["detected_events"], 1)
        self.assertEqual(metrics["false_alarms"], 1)
        self.assertAlmostEqual(metrics["false_alarms_per_hour"], 1.0)
        self.assertAlmostEqual(metrics["time_in_warning"], 2600 / 3600)
        self.assertAlmostEqual(metrics["mean_warning_latency_seconds"], 1000)
        self.assertEqual(metrics["uncertainty"]["test_event_count"], 1)
        self.assertTrue(metrics["uncertainty"]["sparse_test_events"])

    def test_three_test_events_are_not_marked_sparse(self) -> None:
        metrics = event_metrics_for_timeline(
            decision_times_seconds=[0],
            probabilities=[0.1],
            seizure_onsets_seconds=[1000, 2000, 3000],
            monitored_intervals=[(0, 3600)],
        )
        self.assertEqual(metrics["uncertainty"]["test_event_count"], 3)
        self.assertFalse(metrics["uncertainty"]["sparse_test_events"])

    def test_multi_patient_event_metrics_are_macro_averaged(self) -> None:
        accumulator = EventMetricAccumulator(
            AlarmPolicy(threshold=0.5, sph_seconds=300, sop_seconds=1800)
        )
        accumulator.update(
            torch.tensor([0.9, 0.1, 0.1]),
            [
                {
                    "patient_id": "p1",
                    "timeline_start_seconds": 0,
                    "timeline_end_seconds": 0,
                    "seizure_onset_seconds": 1000,
                },
                {
                    "patient_id": "p2",
                    "timeline_start_seconds": 0,
                    "timeline_end_seconds": 0,
                    "seizure_onset_seconds": 1000,
                },
                {
                    "patient_id": "p2",
                    "timeline_start_seconds": 30,
                    "timeline_end_seconds": 30,
                    "seizure_onset_seconds": 2000,
                },
            ],
        )
        result = accumulator.compute()
        self.assertEqual(result["aggregation"], "patient_macro")
        self.assertAlmostEqual(result["event_sensitivity"], 0.5)
        self.assertAlmostEqual(result["pooled_event_sensitivity"], 1 / 3)
        self.assertIn("p1", result["patients"])
        self.assertTrue(
            result["patients"]["p1"]["uncertainty"]["sparse_test_events"]
        )


class NormalizerTests(unittest.TestCase):
    def test_train_fitted_normalizer_round_trip(self) -> None:
        loader = [
            {
                "raw": torch.tensor(
                    [[[0.0, 1.0, 2.0, 3.0], [10.0, 11.0, 12.0, 13.0]]]
                ),
                "label": torch.tensor([0]),
            }
        ]
        normalizer = RobustChannelNormalizer(max_values_per_channel=100).fit(loader)
        restored = RobustChannelNormalizer.from_state_dict(normalizer.state_dict())
        transformed = restored(torch.tensor([[[1.5], [11.5]]]))
        self.assertTrue(torch.allclose(transformed, torch.zeros_like(transformed), atol=1e-6))

    def test_normalizer_samples_late_training_batches(self) -> None:
        loader = CountingLoader(
            [
                {"raw": torch.zeros(1, 1, 1000), "label": torch.tensor([0])},
                {"raw": torch.full((1, 1, 1000), 10.0), "label": torch.tensor([1])},
            ]
        )
        normalizer = RobustChannelNormalizer(max_values_per_channel=100).fit(loader)
        self.assertGreater(float(normalizer.center[0]), 4.0)
        self.assertLess(float(normalizer.center[0]), 6.0)

    def test_collate_keeps_none_metadata_as_rows(self) -> None:
        examples = [
            {
                "raw": torch.zeros(4, 8),
                "label": 0,
                "channel_mask": torch.ones(4),
                "metadata": {"seizure_onset_seconds": None},
            },
            {
                "raw": torch.ones(4, 8),
                "label": 1,
                "channel_mask": torch.ones(4),
                "metadata": {"seizure_onset_seconds": 100.0},
            },
        ]
        result = collate_window_batch(examples)
        self.assertEqual(result["raw"].shape, (2, 4, 8))
        self.assertIsNone(result["metadata"][0]["seizure_onset_seconds"])


class EngineTests(unittest.TestCase):
    def test_fixed_epoch_refit_uses_frozen_count_without_validation_selection(self) -> None:
        config = ModelConfig.from_dict(
            tiny_config().to_dict() | {"experts": ["parallel_cnn"]}
        )
        model = build_model(config)
        train = CountingLoader([batch()])
        test = CountingLoader([batch(offset=0.2)])
        selected_validation = run_epoch(
            model, CountingLoader([batch(offset=0.1)]), stage="experts"
        )
        with tempfile.TemporaryDirectory() as directory:
            result = fit_fixed_epochs(
                model,
                config,
                train,
                Path(directory) / "refit.pt",
                selected_validation=selected_validation,
                decision_threshold=0.6,
                fit_config=FitConfig(epochs=2, stage="experts"),
                preprocessing={
                    "signal_transform": "none_raw_physical_uv",
                    "normalization": "none",
                    "sample_rate_hz": config.sample_rate_hz,
                },
                test_loader=test,
            )
            checkpoint = load_checkpoint(result.checkpoint_path)

        self.assertEqual(len(result.history), 2)
        self.assertEqual(result.best_epoch, 2)
        self.assertEqual(test.iterations, 1)
        self.assertEqual(checkpoint["decision"]["threshold"], 0.6)
        self.assertTrue(checkpoint["training"]["fixed_epoch_refit"])

    def test_run_epoch_reports_all_window_metrics(self) -> None:
        model = build_model(tiny_config())
        result = run_epoch(model, CountingLoader([batch()]), stage="joint")
        for name in ("auroc", "auprc", "sensitivity", "specificity", "f1", "accuracy"):
            self.assertIn(name, result.metrics)
        self.assertEqual(result.samples, 2)

    def test_fit_selects_on_validation_before_one_test_evaluation(self) -> None:
        torch.manual_seed(3)
        config = tiny_config()
        model = build_model(config)
        train = CountingLoader([batch()])
        validation = CountingLoader([batch(offset=0.1)])
        test = CountingLoader([batch(offset=0.2)])
        preprocessing = {
            "signal_transform": "none_raw_physical_uv",
            "normalization": "none",
            "sample_rate_hz": config.sample_rate_hz,
        }
        with tempfile.TemporaryDirectory() as directory:
            result = fit_model(
                model,
                config,
                train,
                validation,
                Path(directory) / "best.pt",
                fit_config=FitConfig(epochs=2, patience=2, stage="joint"),
                loss_config=LossConfig(),
                preprocessing=preprocessing,
                test_loader=test,
            )
            checkpoint = load_checkpoint(result.checkpoint_path)
        self.assertEqual(test.iterations, 1)
        self.assertGreaterEqual(validation.iterations, 2)
        self.assertEqual(checkpoint["training"]["selection_split"], "validation")
        self.assertFalse(checkpoint["training"]["test_used_for_selection"])
        self.assertTrue(math.isfinite(result.best_validation_metric))


class IndependentExpertTrainingTests(unittest.TestCase):
    def test_experts_checkpoint_independently_before_frozen_router(self) -> None:
        config = tiny_config()
        config = type(config).from_dict(
            config.to_dict() | {"experts": ["parallel_cnn", "slimseiz_mamba"]}
        )
        train = CountingLoader([batch()])
        validation = CountingLoader([batch(offset=0.1)])
        test = CountingLoader([batch(offset=0.2)])

        def loader_factory(patient_id, fold_index):
            self.assertEqual((patient_id, fold_index), ("p1", 0))
            return {
                "train": train,
                "train_stats": CountingLoader([batch()]),
                "validation": validation,
                "test": test,
            }

        with tempfile.TemporaryDirectory() as directory:
            result = train_independent_fold(
                patient_id="p1",
                fold_index=0,
                loader_factory=loader_factory,
                output_dir=directory,
                model_config=config,
                expert_fit_config=FitConfig(epochs=1, patience=1, stage="experts"),
                router_fit_config=FitConfig(epochs=1, patience=1, stage="router"),
                fit_normalizer=False,
            )
            expert_checkpoints = {
                name: load_checkpoint(item.checkpoint_path)
                for name, item in result.experts.items()
            }
            router_checkpoint = load_checkpoint(result.router.checkpoint_path)

        self.assertEqual(set(result.experts), set(config.experts))
        self.assertEqual(
            len({item.checkpoint_path for item in result.experts.values()}), 2
        )
        for name, checkpoint in expert_checkpoints.items():
            self.assertEqual(checkpoint["training"]["expert_name"], name)
            self.assertEqual(checkpoint["model_config"]["experts"], [name])
        self.assertEqual(result.uniform.test.samples, 2)
        self.assertEqual(router_checkpoint["training"]["stage"], "router")
        self.assertTrue(router_checkpoint["training"]["experts_frozen"])

    def test_tier_b_selects_on_source_development_then_refits_before_test(self) -> None:
        config = ModelConfig.from_dict(
            tiny_config().to_dict() | {"experts": ["parallel_cnn"]}
        )
        test = CountingLoader([batch(offset=0.4)])
        loaders = {
            "source_selection": CountingLoader([batch()]),
            "source_selection_stats": CountingLoader([batch()]),
            "source_development": CountingLoader([batch(offset=0.1)]),
            "source_all": CountingLoader([batch(offset=0.05)]),
            "source_all_stats": CountingLoader([batch(offset=0.05)]),
            "adaptation_selection": CountingLoader([batch(offset=0.2)]),
            "adaptation_selection_stats": CountingLoader([batch(offset=0.2)]),
            "adaptation_refit": CountingLoader([batch(offset=0.3)]),
            "adaptation_refit_stats": CountingLoader([batch(offset=0.3)]),
            "test": test,
        }

        with tempfile.TemporaryDirectory() as directory:
            result = train_target_adaptive_fold(
                patient_id="p2",
                fold_index=1,
                loader_factory=lambda patient_id, fold_index: loaders,
                output_dir=directory,
                model_config=config,
                expert_fit_config=FitConfig(epochs=1, patience=1, stage="experts"),
                router_fit_config=FitConfig(epochs=1, patience=1, stage="router"),
                fit_normalizer=False,
            )
            expert_checkpoint = load_checkpoint(
                result.experts["parallel_cnn"].checkpoint_path
            )

        self.assertEqual(result.tier, "B")
        self.assertEqual(test.iterations, 3)
        self.assertTrue(expert_checkpoint["training"]["fixed_epoch_refit"])
        self.assertEqual(expert_checkpoint["training"]["target_tier"], "B")


if __name__ == "__main__":
    unittest.main()
