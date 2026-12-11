from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from agent.context import EEGRecord, EEGSessionContext
from agent.logging import SessionJSONLogger
from agent.react import EpilepsyReActAgent, verify_grounded_response
from epilepsy.runtime.predictor import CheckpointPredictor
from tools.profile import EPILEPSY_TOOL_NAMES, build_epilepsy_registry


def make_record(path: Path, *, record_id: str = "edf:test") -> EEGRecord:
    return EEGRecord.from_metadata(
        path,
        record_id=record_id,
        sampling_rate_hz=256,
        channel_names=[f"CH{index:02d}" for index in range(18)],
        duration_seconds=60,
        n_samples=60 * 256,
        metadata={"unit": "uV"},
    )


class FakePredictor:
    def __init__(self, probability: float = 0.72):
        self.probability = probability
        self.calls = []

    def provenance(self):
        return {"checkpoint": "/tmp/fake.ckpt", "model_class": "FakeMoE"}

    def predict_record(self, record, **arguments):
        self.calls.append((record, arguments))
        return {
            "status": "ok",
            "available": True,
            "requested_window": {
                "start_seconds": arguments.get("start_seconds"),
                "end_seconds": arguments.get("end_seconds"),
            },
            "prediction": {
                "label": "preictal",
                "probability": self.probability,
                "probabilities": {
                    "interictal": 1.0 - self.probability,
                    "preictal": self.probability,
                },
                "decision_threshold": 0.5,
            },
            "expert_outputs": {"slimseiz_mamba": {"preictal_probability": 0.7}},
            "router_weights": [0.1, 0.2, 0.2, 0.2, 0.3],
            "uncertainty": {"binary_entropy_bits": 0.85},
            "channel_metadata": {"channels": [f"CH{index:02d}" for index in range(18)]},
            "provenance": self.provenance(),
        }


class RegistryAndContextTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.edf_path = Path(self.temporary_directory.name) / "record.edf"
        self.edf_path.write_bytes(b"test-edf-placeholder")

    def test_explicit_epilepsy_profile_contains_only_four_tools(self):
        registry = build_epilepsy_registry()
        self.assertEqual(registry.names(), list(EPILEPSY_TOOL_NAMES))
        schemas = registry.export_openai_tools()
        self.assertEqual(
            [schema["function"]["name"] for schema in schemas],
            list(EPILEPSY_TOOL_NAMES),
        )
        for schema in schemas:
            self.assertEqual(schema["type"], "function")
            self.assertFalse(schema["function"]["parameters"]["additionalProperties"])
        self.assertNotIn("threshold", schemas[0]["function"]["parameters"]["properties"])

    def test_session_contexts_do_not_share_record_or_evidence(self):
        first = EEGSessionContext(session_id="first")
        second = EEGSessionContext(session_id="second")
        first.register_record(make_record(self.edf_path, record_id="record:first"))
        first.add_evidence({"id": "E_FIRST"})

        self.assertIsNone(second.record)
        self.assertEqual(second.evidence_records, [])
        second.register_record(make_record(self.edf_path, record_id="record:second"))
        self.assertEqual(first.record.record_id, "record:first")
        self.assertEqual(second.record.record_id, "record:second")

    def test_register_edf_accepts_injected_header_reader(self):
        context = EEGSessionContext()
        record = context.register_edf(
            self.edf_path,
            metadata_reader=lambda path: {
                "sampling_rate_hz": 256,
                "channel_names": ["FP1-F7", "F7-T7"],
                "duration_seconds": 12.5,
                "n_samples": 3200,
                "metadata": {"reader": "test", "name": path.name},
            },
        )
        self.assertEqual(record.sampling_rate_hz, 256.0)
        self.assertEqual(record.channel_names, ("FP1-F7", "F7-T7"))
        self.assertEqual(record.metadata["reader"], "test")

    def test_all_placeholders_are_not_implemented_and_non_diagnostic(self):
        registry = build_epilepsy_registry()
        context = EEGSessionContext()
        context.register_record(make_record(self.edf_path))

        for name in EPILEPSY_TOOL_NAMES[1:]:
            result = registry.execute(name, context, {})
            self.assertEqual(result["status"], "not_implemented")
            self.assertEqual(result["capability_status"], "interface_only")
            self.assertFalse(result["available"])
            self.assertTrue(result["non_diagnostic"])
            self.assertIsNone(result["result"])
            self.assertEqual(result["failure_reason"]["code"], "not_implemented")
            self.assertIn("evidence_id", result)

        severity = registry.execute("estimateSeizureSeverity", context, {})
        self.assertIsNone(severity["ess_definition"])
        self.assertIsNone(severity["label_source"])

    def test_predict_seizure_without_record_or_checkpoint_fails_closed(self):
        registry = build_epilepsy_registry()
        context = EEGSessionContext(config={"inference": {"checkpoint": ""}})
        no_record = registry.execute("predictSeizure", context, {})
        self.assertEqual(no_record["failure_reason"]["code"], "record_not_registered")

        context.register_record(make_record(self.edf_path))
        no_checkpoint = registry.execute("predictSeizure", context, {})
        self.assertEqual(no_checkpoint["status"], "unavailable")
        self.assertEqual(
            no_checkpoint["failure_reason"]["code"], "checkpoint_not_configured"
        )
        self.assertNotIn("prediction", no_checkpoint)

    def test_predict_seizure_returns_model_output_and_evidence(self):
        registry = build_epilepsy_registry()
        predictor = FakePredictor(probability=0.72)
        context = EEGSessionContext()
        context.register_record(make_record(self.edf_path))
        context.set_predictor(predictor)

        result = registry.execute(
            "predictSeizure",
            context,
            {"start_seconds": 10, "end_seconds": 40},
        )
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["available"])
        self.assertTrue(result["non_diagnostic"])
        self.assertAlmostEqual(result["prediction"]["probability"], 0.72)
        self.assertEqual(result["provenance"]["model_class"], "FakeMoE")
        self.assertEqual(len(context.evidence_records), 1)
        self.assertEqual(context.evidence_records[0]["id"], result["evidence_id"])
        self.assertEqual(context.evidence_records[0]["record_id"], "edf:test")


class PredictorAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        root = Path(self.temporary_directory.name)
        self.edf_path = root / "record.edf"
        self.edf_path.write_bytes(b"edf")
        self.checkpoint_path = root / "model.pt"
        self.checkpoint_path.write_bytes(b"checkpoint")
        self.record = make_record(self.edf_path)

    def test_existing_checkpoint_without_training_stats_is_refused(self):
        predictor = CheckpointPredictor(
            self.checkpoint_path,
            model_loader=lambda **kwargs: (object(), {"model_config": {}}),
            window_reader=lambda **kwargs: self.fail("reader must not run without stats"),
        )
        result = predictor.predict_record(self.record, start_seconds=0, end_seconds=30)
        self.assertFalse(result["available"])
        self.assertEqual(
            result["failure_reason"]["code"],
            "inference_preprocessor_not_configured",
        )

    def test_protocol_window_length_mismatch_is_refused_before_reading(self):
        checkpoint = {
            "preprocessing": {
                "signal_transform": {
                    "name": "butterworth_bandpass",
                    "low_hz": 0.5,
                    "high_hz": 45.0,
                    "order": 4,
                    "zero_phase": True,
                    "context_seconds": 10.0,
                    "edge_mode": "reflect",
                },
                "normalization": "train_only_channel_robust_zscore",
                "normalizer_state": {"center": [0.0] * 18, "scale": [1.0] * 18},
                "window_seconds": 30,
                "sample_rate_hz": 256,
                "channel_names": [f"CH{index:02d}" for index in range(18)],
            }
        }
        predictor = CheckpointPredictor(
            self.checkpoint_path,
            model_loader=lambda **kwargs: (object(), checkpoint),
            window_reader=lambda **kwargs: self.fail("mismatched window must not be read"),
        )
        result = predictor.predict_record(self.record, start_seconds=0, end_seconds=20)
        self.assertEqual(result["failure_reason"]["code"], "inference_window_mismatch")

    def test_adapter_normalizes_window_and_decodes_moe_output(self):
        try:
            import numpy as np
            import torch
        except ImportError as exc:  # pragma: no cover - declared project dependencies
            self.skipTest(str(exc))

        seen = {}

        class Model:
            def eval(self):
                seen["eval"] = True
                return self

            def __call__(self, raw):
                seen["raw"] = raw.detach().cpu().numpy()
                return SimpleNamespace(
                    probability=torch.tensor([0.8]),
                    expert_probabilities=torch.tensor([[0.6, 0.7, 0.8, 0.9, 0.75]]),
                    router_weights=torch.tensor([[0.1, 0.2, 0.3, 0.15, 0.25]]),
                    diagnostics={"test": True},
                )

        checkpoint = {
            "preprocessing": {
                "signal_transform": {
                    "name": "butterworth_bandpass",
                    "low_hz": 0.5,
                    "high_hz": 45.0,
                    "order": 4,
                    "zero_phase": True,
                    "context_seconds": 10.0,
                    "edge_mode": "reflect",
                },
                "normalization": "train_only_channel_robust_zscore",
                "sample_rate_hz": 256,
                "channel_names": [f"CH{index:02d}" for index in range(18)],
                "normalizer_state": {
                    "type": "robust_channel_iqr",
                    "center": [1.0] * 18,
                    "scale": [2.0] * 18,
                },
            },
            "decision": {
                "threshold": 0.65,
                "sph_seconds": 300,
                "sop_seconds": 1800,
                "refractory_seconds": 14400,
            },
            "model_config": {
                "experts": [
                    "slimseiz_mamba",
                    "ta_sts",
                    "parallel_cnn",
                    "stft_prediction_cnn",
                    "connectivity",
                ]
            },
        }
        window = SimpleNamespace(
            data=np.full((18, 256 * 30), 5.0, dtype=np.float32),
            metadata={
                "sample_rate_hz": 256,
                "physical_unit": "uV",
                "channel_names": [f"CH{index:02d}" for index in range(18)],
                "preprocessing": {
                    "name": "butterworth_bandpass",
                    "low_hz": 0.5,
                    "high_hz": 45.0,
                    "order": 4,
                    "zero_phase": True,
                    "context_seconds": 10.0,
                    "edge_mode": "reflect",
                },
            },
        )
        predictor = CheckpointPredictor(
            self.checkpoint_path,
            model_loader=lambda **kwargs: (Model(), checkpoint),
            window_reader=lambda **kwargs: window,
            device="cpu",
        )
        result = predictor.predict_record(self.record, start_seconds=0, end_seconds=30)

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["prediction"]["label"], "preictal")
        self.assertAlmostEqual(result["prediction"]["probability"], 0.8, places=5)
        for observed, expected in zip(
            result["router_weights"], [0.1, 0.2, 0.3, 0.15, 0.25]
        ):
            self.assertAlmostEqual(observed, expected, places=6)
        self.assertEqual(
            list(result["expert_outputs"]),
            [
                "slimseiz_mamba",
                "ta_sts",
                "parallel_cnn",
                "stft_prediction_cnn",
                "connectivity",
            ],
        )
        self.assertTrue(seen["eval"])
        self.assertTrue(np.allclose(seen["raw"], 2.0))
        self.assertEqual(result["prediction"]["decision_threshold"], 0.65)
        self.assertEqual(result["prediction"]["decision_policy"]["sph_seconds"], 300)
        self.assertEqual(
            result["provenance"]["normalization"],
            "checkpoint_train_only_channel_statistics",
        )
        self.assertEqual(result["provenance"]["signal_transform"], "bandpass")

    def test_checkpoint_transform_selects_filtered_or_raw_reader(self):
        predictor = CheckpointPredictor(self.checkpoint_path)
        filtered = predictor._resolve_signal_transform(
            {
                "signal_transform": {
                    "name": "butterworth_bandpass",
                    "low_hz": 0.5,
                    "high_hz": 45.0,
                    "order": 4,
                    "zero_phase": True,
                    "context_seconds": 10.0,
                    "edge_mode": "reflect",
                }
            }
        )
        self.assertEqual(filtered[0], "bandpass")
        self.assertEqual(filtered[1].low_hz, 0.5)
        self.assertIn("read_preprocessed_edf_window", filtered[2])

        raw = predictor._resolve_signal_transform(
            {"signal_transform": "none_raw_physical_uv"}
        )
        self.assertEqual(raw[0], "raw")
        self.assertIsNone(raw[1])
        self.assertIn("read_edf_window", raw[2])

        missing = predictor._resolve_signal_transform({})
        self.assertEqual(missing["status"], "unavailable")
        self.assertEqual(
            missing["failure_reason"]["code"], "unsupported_signal_transform"
        )


class FakeCompletions:
    def __init__(self):
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            tool_call = SimpleNamespace(
                id="call_predict",
                function=SimpleNamespace(name="predictSeizure", arguments="{}"),
            )
            message = SimpleNamespace(content="先调用预测工具。", tool_calls=[tool_call])
        else:
            message = SimpleNamespace(
                content="已完成研究用途预测。",
                tool_calls=[],
            )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class AgentAndLoggingTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.edf_path = self.root / "record.edf"
        self.edf_path.write_bytes(b"edf")

    def test_no_llm_routes_deterministically(self):
        context = EEGSessionContext()
        context.register_record(make_record(self.edf_path))
        context.set_predictor(FakePredictor())
        agent = EpilepsyReActAgent(context, no_llm=True)

        result = agent.run("请做病灶定位和 ESS 严重度评估")
        self.assertEqual(result.mode, "deterministic_fallback")
        self.assertEqual(
            [step["action"] for step in result.tool_steps],
            ["localizeEpileptogenicZone", "estimateSeizureSeverity"],
        )
        self.assertIn("not_implemented", result.response)
        self.assertEqual(len(context.interactions), 1)

    def test_openai_compatible_tool_call_loop_executes_registry(self):
        context = EEGSessionContext(config={"llm": {"model": "fake-model"}})
        context.register_record(make_record(self.edf_path))
        context.set_predictor(FakePredictor())
        completions = FakeCompletions()
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        agent = EpilepsyReActAgent(context, client=client)

        result = agent.run("请预测发作")
        self.assertEqual(result.mode, "llm_react")
        self.assertEqual(completions.calls, 2)
        self.assertEqual(result.tool_steps[0]["action"], "predictSeizure")
        self.assertTrue(result.evidence_ids)
        self.assertIn(result.evidence_ids[0], result.response)
        self.assertEqual(result.fallback_reason, "response_contract_failed")
        verification_events = [
            event for event in context.events if event.get("event") == "response_verification"
        ]
        self.assertFalse(verification_events[-1]["verification"]["passed"])

    def test_json_logger_redacts_secret_like_config_keys(self):
        context = EEGSessionContext(
            config={
                "llm": {
                    "api_key": "do-not-write-this",
                    "api_key_env": "CUSTOM_KEY",
                    "model": "fake-model",
                }
            },
            session_id="session-test",
        )
        context.register_record(make_record(self.edf_path))
        context.add_evidence({"id": "E_TEST"})
        session_dir = SessionJSONLogger(self.root / "logs").save(context)

        session_payload = json.loads((session_dir / "session.json").read_text("utf-8"))
        self.assertEqual(session_payload["config"]["llm"]["api_key"], "<redacted>")
        self.assertEqual(session_payload["config"]["llm"]["api_key_env"], "<redacted>")
        evidence_payload = json.loads((session_dir / "evidence.json").read_text("utf-8"))
        self.assertEqual(evidence_payload, [{"id": "E_TEST"}])


class ResponseContractTests(unittest.TestCase):
    def test_matching_prediction_and_current_evidence_pass(self):
        steps = [
            {
                "action": "predictSeizure",
                "result": {
                    "status": "ok",
                    "available": True,
                    "evidence_id": "E_PREDICTSEIZURE_0001",
                    "prediction": {
                        "label": "preictal",
                        "probability": 0.72,
                        "decision_threshold": 0.5,
                    },
                    "requested_window": {
                        "start_seconds": 0,
                        "end_seconds": 30,
                        "duration_seconds": 30,
                    },
                },
                "normalization": "train_only_channel_robust_zscore",
            }
        ]
        verification = verify_grounded_response(
            "该窗口为 preictal，概率 72% [E_PREDICTSEIZURE_0001]。",
            steps,
        )
        self.assertTrue(verification["passed"])

    def test_mismatched_prediction_is_rejected(self):
        steps = [
            {
                "action": "predictSeizure",
                "result": {
                    "status": "ok",
                    "available": True,
                    "evidence_id": "E_PREDICTSEIZURE_0001",
                    "prediction": {
                        "label": "preictal",
                        "probability": 0.72,
                        "decision_threshold": 0.5,
                    },
                    "requested_window": {},
                },
            }
        ]
        verification = verify_grounded_response(
            "结果是 interictal，概率 99% [E_PREDICTSEIZURE_0001]。",
            steps,
        )
        self.assertFalse(verification["passed"])
        self.assertIn("prediction_probability_mismatch", verification["reasons"])

    def test_interface_only_result_cannot_be_filled_in_by_llm(self):
        steps = [
            {
                "action": "localizeEpileptogenicZone",
                "result": {
                    "status": "not_implemented",
                    "available": False,
                    "evidence_id": "E_LOCALIZEEPILEPTOGENICZONE_0001",
                },
            }
        ]
        verification = verify_grounded_response(
            "虽然接口未实现，但病灶位于左颞叶 [E_LOCALIZEEPILEPTOGENICZONE_0001]。",
            steps,
        )
        self.assertFalse(verification["passed"])
        self.assertIn("invented_localization", verification["reasons"])

    def test_prediction_claim_without_successful_tool_is_rejected(self):
        steps = [
            {
                "action": "predictSeizure",
                "result": {
                    "status": "unavailable",
                    "available": False,
                    "evidence_id": "E_PREDICTSEIZURE_0001",
                },
            }
        ]
        verification = verify_grounded_response(
            "预测为 preictal [E_PREDICTSEIZURE_0001]。",
            steps,
        )
        self.assertFalse(verification["passed"])
        self.assertIn("prediction_claim_without_evidence", verification["reasons"])


if __name__ == "__main__":
    unittest.main()
