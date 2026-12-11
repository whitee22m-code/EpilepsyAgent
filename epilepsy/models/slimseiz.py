"""SlimSeiz-inspired convolutional selective state-space expert."""

from __future__ import annotations

import torch
from torch import nn

from .common import ExpertOutput, apply_channel_mask, make_group_norm, validate_raw


class SelectiveStateSpaceBlock(nn.Module):
    """Compact, pure-PyTorch selective diagonal state-space block."""

    def __init__(self, model_dim: int, state_dim: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        if model_dim < 1 or state_dim < 1:
            raise ValueError("model_dim and state_dim must be positive")
        self.model_dim = int(model_dim)
        self.state_dim = int(state_dim)
        self.input_projection = nn.Linear(model_dim, model_dim)
        self.gate_projection = nn.Linear(model_dim, model_dim)
        self.step_projection = nn.Linear(model_dim, model_dim)
        self.state_in_projection = nn.Linear(model_dim, state_dim)
        self.state_out_projection = nn.Linear(model_dim, state_dim)
        initial = torch.arange(1, state_dim + 1, dtype=torch.float32).log()
        self.log_dynamics = nn.Parameter(initial.repeat(model_dim, 1))
        self.skip = nn.Parameter(torch.ones(model_dim))
        self.output_projection = nn.Linear(model_dim, model_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(model_dim)
        self.ffn = nn.Sequential(
            nn.Linear(model_dim, model_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim * 2, model_dim),
        )
        self.ffn_norm = nn.LayerNorm(model_dim)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 3 or inputs.shape[-1] != self.model_dim:
            raise ValueError(
                f"inputs must have shape [B, L, {self.model_dim}], got {tuple(inputs.shape)}"
            )
        u = self.input_projection(inputs)
        gate = torch.sigmoid(self.gate_projection(inputs))
        steps = nn.functional.softplus(self.step_projection(inputs)).clamp(max=1.0)
        state_in = torch.tanh(self.state_in_projection(inputs))
        state_out = torch.tanh(self.state_out_projection(inputs))
        dynamics = -nn.functional.softplus(self.log_dynamics)
        state = inputs.new_zeros(inputs.shape[0], self.model_dim, self.state_dim)
        outputs: list[torch.Tensor] = []
        for index in range(inputs.shape[1]):
            delta = steps[:, index].unsqueeze(-1)
            decay = torch.exp(delta * dynamics)
            update = delta * u[:, index].unsqueeze(-1) * state_in[:, index].unsqueeze(1)
            state = decay * state + update
            observed = (state * state_out[:, index].unsqueeze(1)).sum(dim=-1)
            outputs.append(observed + self.skip * u[:, index])
        scanned = torch.stack(outputs, dim=1) * gate
        hidden = self.norm(inputs + self.dropout(self.output_projection(scanned)))
        return self.ffn_norm(hidden + self.dropout(self.ffn(hidden)))


class _TemporalResidual(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                groups=channels,
                bias=False,
            ),
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            make_group_norm(channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.network(inputs)


class SlimSeizMambaExpert(nn.Module):
    """Learn local morphology and long-range preictal temporal dynamics."""

    def __init__(
        self,
        in_channels: int = 18,
        embedding_dim: int = 64,
        hidden_channels: int = 32,
        state_dim: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.temporal_encoder = nn.Sequential(
            nn.Conv1d(
                in_channels,
                hidden_channels,
                kernel_size=21,
                stride=8,
                padding=10,
                bias=False,
            ),
            make_group_norm(hidden_channels),
            nn.GELU(),
            _TemporalResidual(hidden_channels, 9, dropout),
            _TemporalResidual(hidden_channels, 5, dropout),
            nn.AvgPool1d(kernel_size=4, stride=4),
        )
        self.state_space = SelectiveStateSpaceBlock(
            hidden_channels, state_dim=state_dim, dropout=dropout
        )
        self.embedding = nn.Sequential(
            nn.Linear(hidden_channels, embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(embedding_dim, 1)

    def forward(
        self, raw: torch.Tensor, channel_mask: torch.Tensor | None = None
    ) -> ExpertOutput:
        validate_raw(raw, self.in_channels)
        raw = apply_channel_mask(raw, channel_mask)
        tokens = self.temporal_encoder(raw).transpose(1, 2)
        embedding = self.embedding(self.state_space(tokens).mean(dim=1))
        return ExpertOutput(embedding=embedding, logits=self.classifier(embedding).squeeze(-1))
