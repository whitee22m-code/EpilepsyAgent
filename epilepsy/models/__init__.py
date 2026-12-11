"""Seizure prediction experts and heterogeneous mixture-of-experts model."""

from __future__ import annotations

from os import PathLike
from typing import Any, Mapping

import torch

from .common import ExpertOutput
from .connectivity import FunctionalConnectivityExpert
from .factory import (
    ModelConfig,
    assemble_moe_from_expert_checkpoints,
    build_model,
    build_single_expert_model,
)
from .moe import EXPERT_NAMES, HeterogeneousSoftMoE, MoEOutput, SoftMoERouter
from .parallel_cnn import ParallelCNNExpert
from .slimseiz import SelectiveStateSpaceBlock, SlimSeizMambaExpert
from .stft_prediction_cnn import STFTPredictionCNNExpert
from .ta_sts import TripleAttention, TripleAttentionSTExpert


def load_model_from_checkpoint(
    checkpoint_path: str | PathLike[str],
    device: str | torch.device = "cpu",
    strict: bool = True,
    expected_config: Mapping[str, Any] | ModelConfig | None = None,
    config: Mapping[str, Any] | None = None,
) -> tuple[HeterogeneousSoftMoE, dict[str, Any]]:
    """Stable inference API used by Agent tool backends.

    Returns an evaluation-mode model and the validated checkpoint metadata.
    Importing lazily prevents the model package from depending on the training
    engine during normal forward-only use.
    """

    from epilepsy.training.checkpoint import load_checkpoint

    if expected_config is not None and config is not None:
        raise ValueError("pass either expected_config or config, not both")
    expected_config = expected_config if expected_config is not None else config
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    actual_config = ModelConfig.from_dict(checkpoint["model_config"])
    if expected_config is not None:
        expected = (
            expected_config
            if isinstance(expected_config, ModelConfig)
            else ModelConfig.from_dict(expected_config)
        )
        if expected != actual_config:
            raise ValueError(
                "checkpoint model configuration does not match expected configuration: "
                f"expected={expected.to_dict()}, actual={actual_config.to_dict()}"
            )
    model = build_model(actual_config).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=strict)
    model.eval()
    return model, checkpoint


__all__ = [
    "EXPERT_NAMES",
    "ExpertOutput",
    "FunctionalConnectivityExpert",
    "HeterogeneousSoftMoE",
    "ModelConfig",
    "MoEOutput",
    "ParallelCNNExpert",
    "SelectiveStateSpaceBlock",
    "SlimSeizMambaExpert",
    "STFTPredictionCNNExpert",
    "SoftMoERouter",
    "TripleAttention",
    "TripleAttentionSTExpert",
    "assemble_moe_from_expert_checkpoints",
    "build_model",
    "build_single_expert_model",
    "load_model_from_checkpoint",
]
