"""Heterogeneous soft mixture-of-experts seizure predictor."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import torch
from torch import nn

from .common import ExpertOutput


DEFAULT_EXPERT_NAMES = (
    "slimseiz_mamba",
    "ta_sts",
    "parallel_cnn",
    "stft_prediction_cnn",
    "connectivity",
)
SUPPORTED_EXPERT_NAMES = DEFAULT_EXPERT_NAMES
# Backward-compatible public name: it denotes the current project default.
EXPERT_NAMES = DEFAULT_EXPERT_NAMES


@dataclass
class MoEOutput:
    """Prediction, expert evidence, and router diagnostics for one batch."""

    logits: torch.Tensor
    probability: torch.Tensor
    expert_logits: torch.Tensor
    expert_probabilities: torch.Tensor
    router_weights: torch.Tensor
    expert_embeddings: torch.Tensor
    load_balance_loss: torch.Tensor
    router_entropy: torch.Tensor
    diagnostics: dict[str, torch.Tensor] = field(default_factory=dict)


class SoftMoERouter(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_experts: int,
        hidden_dim: int = 64,
        temperature: float = 1.0,
        top_k: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("router temperature must be positive")
        if top_k is not None and not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be between 1 and num_experts")
        self.num_experts = int(num_experts)
        self.temperature = float(temperature)
        self.top_k = top_k
        self.network = nn.Sequential(
            nn.LayerNorm(embedding_dim * num_experts),
            nn.Linear(embedding_dim * num_experts, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_experts),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        if embeddings.ndim != 3 or embeddings.shape[1] != self.num_experts:
            raise ValueError(
                f"embeddings must have shape [B, {self.num_experts}, D], "
                f"got {tuple(embeddings.shape)}"
            )
        router_logits = self.network(embeddings.flatten(start_dim=1)) / self.temperature
        weights = torch.softmax(router_logits, dim=-1)
        if self.top_k is not None and self.top_k < self.num_experts:
            indices = weights.topk(self.top_k, dim=-1).indices
            keep = torch.zeros_like(weights, dtype=torch.bool).scatter_(1, indices, True)
            weights = weights.masked_fill(~keep, 0.0)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return weights


class HeterogeneousSoftMoE(nn.Module):
    """Fuse local, temporal, spatial, and spectral binary experts.

    Probability-space fusion is the default because each expert is a calibrated
    binary predictor. The mixed probability is converted back to a stable logit
    so the training loop can consistently use ``BCEWithLogitsLoss``.
    """

    def __init__(
        self,
        experts: Mapping[str, nn.Module],
        embedding_dim: int = 64,
        router_hidden_dim: int = 64,
        router_temperature: float = 1.0,
        router_top_k: int | None = None,
        mixture_space: str = "probability",
        router_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        expert_names = tuple(experts)
        if not expert_names:
            raise ValueError("experts must contain at least one expert")
        if len(set(expert_names)) != len(expert_names):
            raise ValueError("experts must not contain duplicate names")
        if mixture_space not in {"probability", "logit"}:
            raise ValueError("mixture_space must be 'probability' or 'logit'")
        self.experts = nn.ModuleDict(experts)
        self.expert_names = expert_names
        self.mixture_space = mixture_space
        self.router = SoftMoERouter(
            embedding_dim=embedding_dim,
            num_experts=len(experts),
            hidden_dim=router_hidden_dim,
            temperature=router_temperature,
            top_k=router_top_k,
            dropout=router_dropout,
        )

    def freeze_experts(self, frozen: bool = True) -> None:
        for parameter in self.experts.parameters():
            parameter.requires_grad_(not frozen)

    def forward(
        self, raw: torch.Tensor, channel_mask: torch.Tensor | None = None
    ) -> MoEOutput:
        expert_outputs: list[ExpertOutput] = [
            expert(raw, channel_mask=channel_mask) for expert in self.experts.values()
        ]
        embeddings = torch.stack([output.embedding for output in expert_outputs], dim=1)
        expert_logits = torch.stack([output.logits for output in expert_outputs], dim=1)
        expert_probabilities = torch.sigmoid(expert_logits)
        weights = self.router(embeddings)

        if self.mixture_space == "logit":
            logits = (weights * expert_logits).sum(dim=1)
            probability = torch.sigmoid(logits)
        else:
            probability = (weights * expert_probabilities).sum(dim=1)
            eps = torch.finfo(probability.dtype).eps
            logits = torch.logit(probability.clamp(min=eps, max=1.0 - eps))

        importance = weights.mean(dim=0)
        num_experts = weights.shape[1]
        load_balance_loss = num_experts * importance.square().sum() - 1.0
        per_sample_entropy = -(weights.clamp_min(1e-8) * weights.clamp_min(1e-8).log()).sum(dim=1)
        router_entropy = per_sample_entropy.mean()
        diagnostics = {
            "expert_importance": importance,
            "normalized_entropy": router_entropy / torch.log(weights.new_tensor(float(num_experts))),
            "effective_experts": per_sample_entropy.exp().mean(),
            "max_router_weight": weights.max(dim=1).values.mean(),
        }
        return MoEOutput(
            logits=logits,
            probability=probability,
            expert_logits=expert_logits,
            expert_probabilities=expert_probabilities,
            router_weights=weights,
            expert_embeddings=embeddings,
            load_balance_loss=load_balance_loss,
            router_entropy=router_entropy,
            diagnostics=diagnostics,
        )
