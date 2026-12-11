"""Validated model configuration and factory functions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from os import PathLike
from typing import Any, Mapping

import torch

from .connectivity import FunctionalConnectivityExpert
from .moe import (
    DEFAULT_EXPERT_NAMES,
    HeterogeneousSoftMoE,
    SUPPORTED_EXPERT_NAMES,
)
from .parallel_cnn import ParallelCNNExpert
from .slimseiz import SlimSeizMambaExpert
from .stft_prediction_cnn import STFTPredictionCNNExpert
from .ta_sts import TripleAttentionSTExpert


@dataclass(frozen=True)
class ModelConfig:
    architecture: str = "heterogeneous_soft_moe"
    in_channels: int = 18
    sample_rate_hz: int = 256
    embedding_dim: int = 64
    router_hidden_dim: int = 64
    router_temperature: float = 1.0
    router_top_k: int | None = None
    mixture_space: str = "probability"
    dropout: float = 0.1
    experts: tuple[str, ...] = DEFAULT_EXPERT_NAMES
    parallel_branch_channels: int = 16
    parallel_kernels: tuple[int, ...] = (7, 15, 31, 63)
    slimseiz_hidden_channels: int = 32
    slimseiz_state_dim: int = 8
    prediction_stft_base_channels: int = 8
    prediction_stft_n_fft: int = 128
    prediction_stft_hop_length: int = 32
    prediction_stft_low_hz: float = 0.5
    prediction_stft_high_hz: float = 45.0
    connectivity_n_fft: int = 256
    connectivity_bands: tuple[tuple[float, float], ...] = (
        (0.5, 4.0),
        (4.0, 8.0),
        (8.0, 13.0),
        (13.0, 30.0),
        (30.0, 45.0),
    )
    connectivity_hidden_dim: int = 128
    ta_sts_feature_dim: int = 24
    ta_sts_temporal_kernels: tuple[int, ...] = (3, 7, 15)
    ta_sts_bands: tuple[tuple[float, float], ...] = (
        (0.5, 4.0),
        (4.0, 8.0),
        (8.0, 13.0),
        (13.0, 30.0),
        (30.0, 45.0),
    )

    def __post_init__(self) -> None:
        if self.architecture != "heterogeneous_soft_moe":
            raise ValueError(f"unsupported architecture: {self.architecture}")
        if self.in_channels < 1 or self.embedding_dim < 1:
            raise ValueError("in_channels and embedding_dim must be positive")
        if self.sample_rate_hz < 1:
            raise ValueError("sample_rate_hz must be positive")
        if self.router_temperature <= 0:
            raise ValueError("router_temperature must be positive")
        if self.mixture_space not in {"probability", "logit"}:
            raise ValueError("mixture_space must be probability or logit")
        if not self.experts:
            raise ValueError("experts must contain at least one expert")
        if len(set(self.experts)) != len(self.experts):
            raise ValueError("experts must not contain duplicate names")
        unknown = sorted(set(self.experts).difference(SUPPORTED_EXPERT_NAMES))
        if unknown:
            raise ValueError(f"unknown experts: {unknown}")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["experts"] = list(self.experts)
        payload["expert_names"] = list(self.experts)
        payload["num_classes"] = 2
        payload["labels"] = ["interictal", "preictal"]
        return payload

    @classmethod
    def from_dict(cls, config: Mapping[str, Any] | None) -> "ModelConfig":
        if config is None:
            return cls()
        source: Mapping[str, Any] = config
        derived: dict[str, Any] = {}
        if "model" in config:
            source = config["model"]
            channels = config.get("channels", {})
            preprocessing = config.get("preprocessing", {})
            if isinstance(channels, Mapping) and isinstance(channels.get("names"), list):
                derived["in_channels"] = len(channels["names"])
            if isinstance(preprocessing, Mapping) and "sampling_rate_hz" in preprocessing:
                derived["sample_rate_hz"] = preprocessing["sampling_rate_hz"]

        aliases = {
            "name": "architecture",
            "top_k": "router_top_k",
        }
        valid = {field.name for field in fields(cls)}
        values = dict(derived)
        if "experts" not in source and "expert_names" in source:
            values["experts"] = source["expert_names"]
        for key, value in source.items():
            key = aliases.get(key, key)
            if key in valid:
                values[key] = value
        for key in (
            "connectivity_bands",
            "experts",
            "parallel_kernels",
            "ta_sts_bands",
            "ta_sts_temporal_kernels",
        ):
            if key in values:
                values[key] = tuple(values[key])
        for key in ("connectivity_bands", "ta_sts_bands"):
            if key in values:
                values[key] = tuple(tuple(band) for band in values[key])
        return cls(**values)


def _expert_builders(config: ModelConfig) -> dict[str, Any]:
    return {
        "parallel_cnn": lambda: ParallelCNNExpert(
            in_channels=config.in_channels,
            embedding_dim=config.embedding_dim,
            branch_channels=config.parallel_branch_channels,
            kernels=config.parallel_kernels,
            dropout=config.dropout,
        ),
        "slimseiz_mamba": lambda: SlimSeizMambaExpert(
            in_channels=config.in_channels,
            embedding_dim=config.embedding_dim,
            hidden_channels=config.slimseiz_hidden_channels,
            state_dim=config.slimseiz_state_dim,
            dropout=config.dropout,
        ),
        "stft_prediction_cnn": lambda: STFTPredictionCNNExpert(
            in_channels=config.in_channels,
            embedding_dim=config.embedding_dim,
            sample_rate_hz=config.sample_rate_hz,
            base_channels=config.prediction_stft_base_channels,
            n_fft=config.prediction_stft_n_fft,
            hop_length=config.prediction_stft_hop_length,
            low_hz=config.prediction_stft_low_hz,
            high_hz=config.prediction_stft_high_hz,
            dropout=config.dropout,
        ),
        "connectivity": lambda: FunctionalConnectivityExpert(
            in_channels=config.in_channels,
            embedding_dim=config.embedding_dim,
            sample_rate_hz=config.sample_rate_hz,
            n_fft=config.connectivity_n_fft,
            bands=config.connectivity_bands,
            hidden_dim=config.connectivity_hidden_dim,
            dropout=config.dropout,
        ),
        "ta_sts": lambda: TripleAttentionSTExpert(
            in_channels=config.in_channels,
            embedding_dim=config.embedding_dim,
            sample_rate_hz=config.sample_rate_hz,
            feature_dim=config.ta_sts_feature_dim,
            temporal_kernels=config.ta_sts_temporal_kernels,
            bands=config.ta_sts_bands,
            dropout=config.dropout,
        ),
    }


def build_model(config: ModelConfig | Mapping[str, Any] | None = None) -> HeterogeneousSoftMoE:
    config = config if isinstance(config, ModelConfig) else ModelConfig.from_dict(config)
    builders = _expert_builders(config)
    missing = [name for name in config.experts if name not in builders]
    if missing:
        raise ValueError(f"expert builders are not registered yet: {missing}")
    experts = {name: builders[name]() for name in config.experts}
    return HeterogeneousSoftMoE(
        experts=experts,
        embedding_dim=config.embedding_dim,
        router_hidden_dim=config.router_hidden_dim,
        router_temperature=config.router_temperature,
        router_top_k=config.router_top_k,
        mixture_space=config.mixture_space,
        router_dropout=config.dropout,
    )


def build_single_expert_model(
    config: ModelConfig | Mapping[str, Any], expert_name: str
) -> HeterogeneousSoftMoE:
    """Construct a one-expert training model without a shared expert optimizer."""

    resolved = config if isinstance(config, ModelConfig) else ModelConfig.from_dict(config)
    if expert_name not in resolved.experts:
        raise ValueError(f"expert {expert_name!r} is not configured")
    return build_model(replace(resolved, experts=(expert_name,)))


def assemble_moe_from_expert_checkpoints(
    config: ModelConfig | Mapping[str, Any],
    checkpoint_paths: Mapping[str, str | PathLike[str]],
    map_location: str | torch.device = "cpu",
) -> HeterogeneousSoftMoE:
    """Assemble named expert weights while deliberately discarding solo routers."""

    from epilepsy.training.checkpoint import load_checkpoint

    resolved = config if isinstance(config, ModelConfig) else ModelConfig.from_dict(config)
    expected = set(resolved.experts)
    actual = set(checkpoint_paths)
    if actual != expected:
        raise ValueError(
            f"expert checkpoint roster mismatch; missing={sorted(expected - actual)}, "
            f"unexpected={sorted(actual - expected)}"
        )
    model = build_model(resolved)
    for expert_name in resolved.experts:
        checkpoint = load_checkpoint(checkpoint_paths[expert_name], map_location=map_location)
        training = checkpoint["training"]
        if training.get("expert_name") != expert_name:
            raise ValueError(
                f"checkpoint for {expert_name!r} identifies "
                f"{training.get('expert_name')!r}"
            )
        checkpoint_config = ModelConfig.from_dict(checkpoint["model_config"])
        if checkpoint_config.experts != (expert_name,):
            raise ValueError(f"checkpoint for {expert_name!r} is not a single-expert model")
        prefix = f"experts.{expert_name}."
        expert_state = {
            key.removeprefix(prefix): value
            for key, value in checkpoint["model_state"].items()
            if key.startswith(prefix)
        }
        if not expert_state:
            raise ValueError(f"checkpoint for {expert_name!r} contains no expert tensors")
        model.experts[expert_name].load_state_dict(expert_state, strict=True)
    return model
