from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from epilepsy.features import frequency_bin_mask
from epilepsy.models import (
    EXPERT_NAMES,
    FunctionalConnectivityExpert,
    HeterogeneousSoftMoE,
    ModelConfig,
    ParallelCNNExpert,
    SelectiveStateSpaceBlock,
    SlimSeizMambaExpert,
    STFTPredictionCNNExpert,
    TripleAttention,
    TripleAttentionSTExpert,
    assemble_moe_from_expert_checkpoints,
    build_model,
    build_single_expert_model,
    load_model_from_checkpoint,
)
from epilepsy.training import make_checkpoint, save_checkpoint


def tiny_config() -> ModelConfig:
    return ModelConfig(
        in_channels=4,
        sample_rate_hz=64,
        embedding_dim=16,
        router_hidden_dim=12,
        dropout=0.0,
        parallel_branch_channels=4,
        parallel_kernels=(7, 15, 31),
        slimseiz_hidden_channels=8,
        slimseiz_state_dim=4,
        prediction_stft_base_channels=4,
        prediction_stft_n_fft=32,
        prediction_stft_hop_length=8,
        prediction_stft_low_hz=2.0,
        prediction_stft_high_hz=20.0,
        connectivity_n_fft=32,
        connectivity_bands=((2.0, 4.0), (4.0, 8.0)),
        connectivity_hidden_dim=12,
        ta_sts_feature_dim=8,
        ta_sts_temporal_kernels=(3, 7, 15),
        ta_sts_bands=((2.0, 4.0), (4.0, 8.0)),
    )


def preprocessing(config: ModelConfig) -> dict:
    return {
        "normalization": "train_only_channel_robust_zscore",
        "normalizer_state": {
            "type": "robust_channel_iqr",
            "center": torch.zeros(config.in_channels),
            "scale": torch.ones(config.in_channels),
        },
        "signal_transform": {
            "name": "butterworth_bandpass",
            "low_hz": 0.5,
            "high_hz": 20.0,
            "order": 4,
            "zero_phase": True,
            "context_seconds": 10.0,
            "edge_mode": "reflect",
        },
        "sample_rate_hz": config.sample_rate_hz,
        "channel_names": [f"C{index}" for index in range(config.in_channels)],
    }


class ExpertTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.raw = torch.randn(2, 4, 256)
        self.mask = torch.tensor([[1, 1, 1, 1], [1, 0, 1, 1]], dtype=torch.float32)

    def test_parallel_cnn_contract_and_fully_masked_input(self) -> None:
        expert = ParallelCNNExpert(
            4,
            16,
            branch_channels=4,
            kernels=(7, 15, 31),
            dropout=0,
        )
        for mask in (self.mask, torch.zeros_like(self.mask)):
            output = expert(self.raw, channel_mask=mask)
            self.assertEqual(output.embedding.shape, (2, 16))
            self.assertEqual(output.logits.shape, (2,))
            self.assertTrue(torch.isfinite(output.embedding).all())
            self.assertTrue(torch.isfinite(output.logits).all())

    def test_selective_state_space_preserves_shape_and_gradients(self) -> None:
        block = SelectiveStateSpaceBlock(model_dim=12, state_dim=4, dropout=0)
        inputs = torch.randn(2, 24, 12, requires_grad=True)
        outputs = block(inputs)
        self.assertEqual(outputs.shape, inputs.shape)
        outputs.square().mean().backward()
        self.assertIsNotNone(inputs.grad)
        self.assertTrue(torch.isfinite(inputs.grad).all())

    def test_slimseiz_contract_and_fully_masked_input(self) -> None:
        expert = SlimSeizMambaExpert(
            4, 16, hidden_channels=8, state_dim=4, dropout=0
        )
        for mask in (self.mask, torch.zeros_like(self.mask)):
            output = expert(self.raw, channel_mask=mask)
            self.assertEqual(output.embedding.shape, (2, 16))
            self.assertEqual(output.logits.shape, (2,))
            self.assertTrue(torch.isfinite(output.embedding).all())
            self.assertTrue(torch.isfinite(output.logits).all())

    def test_frequency_bin_mask_selects_hand_derived_bins(self) -> None:
        mask = frequency_bin_mask(64, 32, 2.0, 20.0)
        self.assertEqual(mask.nonzero(as_tuple=False).squeeze(1).tolist(), list(range(1, 11)))

    def test_stft_prediction_cnn_contract_and_fully_masked_input(self) -> None:
        expert = STFTPredictionCNNExpert(
            4,
            16,
            sample_rate_hz=64,
            base_channels=4,
            n_fft=32,
            hop_length=8,
            low_hz=2.0,
            high_hz=20.0,
            dropout=0,
        )
        for mask in (self.mask, torch.zeros_like(self.mask)):
            output = expert(self.raw, channel_mask=mask)
            self.assertEqual(output.embedding.shape, (2, 16))
            self.assertEqual(output.logits.shape, (2,))
            self.assertTrue(torch.isfinite(output.embedding).all())
            self.assertTrue(torch.isfinite(output.logits).all())

    def test_connectivity_features_use_unique_edges_and_signal_similarity(self) -> None:
        expert = FunctionalConnectivityExpert(
            3,
            8,
            sample_rate_hz=64,
            n_fft=32,
            bands=((2.0, 4.0), (4.0, 8.0)),
            hidden_dim=12,
            dropout=0,
        )
        time = torch.arange(128, dtype=torch.float32) / 64.0
        sine = torch.sin(2 * torch.pi * 4.0 * time)
        raw = torch.stack((sine, sine, torch.zeros_like(sine))).unsqueeze(0)
        features = expert.connectivity_features(raw, channel_mask=None)
        self.assertEqual(features.shape, (1, 3 * 3))
        self.assertGreater(float(features[0, 0]), float(features[0, 1]))
        self.assertGreater(float(features[0, 0]), float(features[0, 2]))

    def test_connectivity_expert_contract_and_fully_masked_input(self) -> None:
        expert = FunctionalConnectivityExpert(
            4,
            16,
            sample_rate_hz=64,
            n_fft=32,
            bands=((2.0, 4.0), (4.0, 8.0)),
            hidden_dim=12,
            dropout=0,
        )
        for mask in (self.mask, torch.zeros_like(self.mask)):
            output = expert(self.raw, channel_mask=mask)
            self.assertEqual(output.embedding.shape, (2, 16))
            self.assertEqual(output.logits.shape, (2,))
            self.assertTrue(torch.isfinite(output.embedding).all())
            self.assertTrue(torch.isfinite(output.logits).all())

    def test_triple_attention_preserves_shape_and_gradients(self) -> None:
        attention = TripleAttention(feature_dim=8)
        inputs = torch.randn(2, 8, 4, 16, requires_grad=True)
        outputs = attention(inputs)
        self.assertEqual(outputs.shape, inputs.shape)
        outputs.mean().backward()
        self.assertIsNotNone(inputs.grad)
        self.assertTrue(torch.isfinite(inputs.grad).all())

    def test_ta_sts_contract_and_fully_masked_input(self) -> None:
        expert = TripleAttentionSTExpert(
            4,
            16,
            sample_rate_hz=64,
            feature_dim=8,
            temporal_kernels=(3, 7, 15),
            bands=((2.0, 4.0), (4.0, 8.0)),
            dropout=0,
        )
        for mask in (self.mask, torch.zeros_like(self.mask)):
            output = expert(self.raw, channel_mask=mask)
            self.assertEqual(output.embedding.shape, (2, 16))
            self.assertEqual(output.logits.shape, (2,))
            self.assertTrue(torch.isfinite(output.embedding).all())
            self.assertTrue(torch.isfinite(output.logits).all())


class MoETests(unittest.TestCase):
    def test_single_expert_models_and_named_checkpoint_assembly(self) -> None:
        config = tiny_config()
        paths = {}
        expected_states = {}
        with tempfile.TemporaryDirectory() as directory:
            for ordinal, expert_name in enumerate(config.experts, start=1):
                model = build_single_expert_model(config, expert_name)
                self.assertEqual(model.expert_names, (expert_name,))
                for parameter in model.experts[expert_name].parameters():
                    parameter.data.fill_(ordinal / 10.0)
                expected_states[expert_name] = {
                    key: value.detach().clone()
                    for key, value in model.experts[expert_name].state_dict().items()
                }
                checkpoint = make_checkpoint(
                    model_config=ModelConfig.from_dict(
                        config.to_dict() | {"experts": [expert_name]}
                    ).to_dict(),
                    model_state=model.state_dict(),
                    preprocessing=preprocessing(config),
                    decision={"threshold": 0.5},
                    training={
                        "selection_split": "validation",
                        "test_used_for_selection": False,
                        "expert_name": expert_name,
                        "protocol": "unit_test",
                        "fold_id": "fold0",
                    },
                    metrics={"validation": {}},
                )
                path = Path(directory) / expert_name / "best.pt"
                save_checkpoint(path, checkpoint)
                paths[expert_name] = path

            assembled = assemble_moe_from_expert_checkpoints(config, paths)

        self.assertEqual(assembled.expert_names, config.experts)
        for expert_name, expected in expected_states.items():
            actual = assembled.experts[expert_name].state_dict()
            self.assertEqual(set(actual), set(expected))
            for key in expected:
                self.assertTrue(torch.equal(actual[key], expected[key]))

    def test_project_configs_select_the_five_expert_roster(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        for filename in ("epilepsy_config.json", "epilepsy_loso_config.json"):
            with self.subTest(filename=filename):
                payload = json.loads((project_root / "configs" / filename).read_text())
                self.assertEqual(tuple(payload["model"]["experts"]), EXPERT_NAMES)
                self.assertEqual(ModelConfig.from_dict(payload).experts, EXPERT_NAMES)

    def test_model_config_preserves_an_ordered_custom_expert_roster(self) -> None:
        config = ModelConfig.from_dict(
            {"model": {"experts": ["parallel_cnn", "connectivity"]}}
        )
        self.assertEqual(config.experts, ("parallel_cnn", "connectivity"))
        self.assertEqual(
            config.to_dict()["expert_names"], ["parallel_cnn", "connectivity"]
        )

    def test_model_config_rejects_invalid_expert_rosters(self) -> None:
        for experts, message in (
            ([], "at least one"),
            (["parallel_cnn", "parallel_cnn"], "duplicate"),
            (["not_a_real_expert"], "unknown"),
        ):
            with self.subTest(experts=experts):
                with self.assertRaisesRegex(ValueError, message):
                    ModelConfig.from_dict({"model": {"experts": experts}})

    def test_moe_accepts_a_non_default_ordered_expert_mapping(self) -> None:
        experts = {
            "parallel_cnn": ParallelCNNExpert(
                4, 16, branch_channels=4, kernels=(7, 15, 31), dropout=0
            ),
            "slimseiz_mamba": SlimSeizMambaExpert(
                4, 16, hidden_channels=8, state_dim=4, dropout=0
            ),
        }
        model = HeterogeneousSoftMoE(experts, embedding_dim=16, router_hidden_dim=8)
        output = model(torch.randn(2, 4, 256))
        self.assertEqual(model.expert_names, ("parallel_cnn", "slimseiz_mamba"))
        self.assertEqual(output.router_weights.shape, (2, 2))
        self.assertTrue(torch.allclose(output.router_weights.sum(1), torch.ones(2)))

    def test_soft_router_outputs_normalized_weights_and_gradients(self) -> None:
        model = build_model(tiny_config())
        raw = torch.randn(3, 4, 256)
        output = model(raw)
        self.assertEqual(output.expert_embeddings.shape, (3, 5, 16))
        self.assertEqual(output.expert_logits.shape, (3, 5))
        self.assertEqual(output.probability.shape, (3,))
        self.assertTrue(torch.allclose(output.router_weights.sum(1), torch.ones(3), atol=1e-6))
        self.assertGreaterEqual(float(output.load_balance_loss), -1e-6)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            output.logits, torch.tensor([0.0, 1.0, 0.0])
        )
        loss.backward()
        self.assertTrue(any(parameter.grad is not None for parameter in model.router.parameters()))
        self.assertTrue(any(parameter.grad is not None for parameter in model.experts.parameters()))

    def test_full_30_second_shape_smoke_with_compact_test_widths(self) -> None:
        config = tiny_config()
        model = build_model(config).eval()
        raw = torch.randn(2, config.in_channels, 30 * config.sample_rate_hz)
        with torch.no_grad():
            output = model(raw)
        self.assertEqual(output.probability.shape, (2,))
        self.assertTrue(torch.isfinite(output.probability).all())

    def test_default_model_accepts_native_30_second_chbmit_window(self) -> None:
        config = ModelConfig()
        model = build_model(config).eval()
        raw = torch.randn(1, 18, 30 * 256)
        with torch.no_grad():
            output = model(raw)
        self.assertEqual(output.expert_logits.shape, (1, 5))
        self.assertTrue(torch.isfinite(output.probability).all())

    def test_checkpoint_round_trip_and_config_validation(self) -> None:
        config = tiny_config()
        model = build_model(config)
        checkpoint = make_checkpoint(
            model_config=config.to_dict(),
            model_state=model.state_dict(),
            preprocessing=preprocessing(config),
            decision={
                "threshold": 0.6,
                "alarm_policy": {"sph_seconds": 300, "sop_seconds": 1800},
            },
            training={
                "selection_split": "validation",
                "test_used_for_selection": False,
                "epoch": 2,
            },
            metrics={"validation": {"auprc": 0.7}},
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save_checkpoint(path, checkpoint)
            loaded, metadata = load_model_from_checkpoint(path, expected_config=config)
            self.assertFalse(loaded.training)
            self.assertEqual(metadata["decision"]["threshold"], 0.6)
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_model_from_checkpoint(
                    path, expected_config=ModelConfig.from_dict(config.to_dict() | {"in_channels": 5})
                )

    def test_checkpoint_expert_names_match_project_config(self) -> None:
        self.assertEqual(
            EXPERT_NAMES,
            (
                "slimseiz_mamba",
                "ta_sts",
                "parallel_cnn",
                "stft_prediction_cnn",
                "connectivity",
            ),
        )
        self.assertEqual(ModelConfig().to_dict()["expert_names"], list(EXPERT_NAMES))

    def test_deleted_legacy_expert_names_are_rejected(self) -> None:
        for name in ("inception_time", "tcn", "gat", "stft_cnn"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "unknown experts"):
                    ModelConfig(experts=(name,))


if __name__ == "__main__":
    unittest.main()
