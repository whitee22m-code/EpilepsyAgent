"""Train/validation/test loops for heterogeneous seizure-prediction MoE."""

from __future__ import annotations

import math
import os
import random
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import torch
from torch import nn

from epilepsy.features import RobustChannelNormalizer
from epilepsy.models import HeterogeneousSoftMoE, ModelConfig

from .checkpoint import load_checkpoint, make_checkpoint, save_checkpoint
from .metrics import AlarmPolicy, EventMetricAccumulator, binary_window_metrics


Batch = Mapping[str, Any]
Stage = Literal["experts", "router", "joint"]


class BatchLoader(Protocol):
    def __iter__(self) -> Iterable[Batch]: ...

    def __len__(self) -> int: ...


@dataclass(frozen=True)
class LossConfig:
    expert_loss_weight: float = 0.25
    load_balance_weight: float = 0.01
    entropy_weight: float = 0.0
    positive_class_weight: float | None = None


@dataclass(frozen=True)
class FitConfig:
    epochs: int = 50
    patience: int = 10
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    threshold: float = 0.5
    selection_metric: str = "auprc"
    selection_mode: Literal["max", "min"] = "max"
    gradient_clip_norm: float | None = 5.0
    stage: Stage = "joint"
    seed: int = 42
    progress: bool = False


@dataclass
class EpochResult:
    loss: float
    metrics: dict[str, float]
    event_metrics: dict[str, Any]
    router_diagnostics: dict[str, Any]
    samples: int


@dataclass
class FitResult:
    checkpoint_path: Path
    best_epoch: int
    best_validation_metric: float
    history: list[dict[str, Any]]
    validation: EpochResult
    test: EpochResult | None


def select_threshold(labels: Any, probabilities: Any) -> float:
    """Select validation threshold by F1, sensitivity, then higher threshold."""

    labels_array = np.asarray(labels, dtype=np.int64).reshape(-1)
    probabilities_array = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if labels_array.size == 0 or labels_array.size != probabilities_array.size:
        raise ValueError("labels and probabilities must be non-empty and aligned")
    if not np.isfinite(probabilities_array).all():
        raise ValueError("probabilities must be finite")
    if not set(np.unique(labels_array)).issubset({0, 1}):
        raise ValueError("labels must be binary")
    if np.unique(labels_array).size < 2:
        return 0.5
    candidates = sorted(
        {0.0, 0.5, 1.0, *np.clip(probabilities_array, 0.0, 1.0).tolist()}
    )
    best_threshold = 0.5
    best_key = (-math.inf, -math.inf, -math.inf)
    for threshold in candidates:
        metrics = binary_window_metrics(
            labels_array, probabilities_array, threshold=float(threshold)
        )
        f1 = float(metrics["f1"])
        sensitivity = float(metrics["sensitivity"])
        key = (
            f1 if math.isfinite(f1) else -math.inf,
            sensitivity if math.isfinite(sensitivity) else -math.inf,
            float(threshold),
        )
        if key > best_key:
            best_key = key
            best_threshold = float(threshold)
    return best_threshold


def predict_probabilities(
    model: HeterogeneousSoftMoE,
    loader: BatchLoader,
    *,
    device: str | torch.device = "cpu",
    normalizer: RobustChannelNormalizer | None = None,
    uniform_experts: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Run one ordered inference pass and return labels, scores, and metadata."""

    resolved = resolve_device(device)
    model.to(resolved)
    model.eval()
    labels_all: list[torch.Tensor] = []
    probabilities_all: list[torch.Tensor] = []
    metadata_all: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch in loader:
            raw, labels, channel_mask, metadata = _prepare_batch(batch, resolved, normalizer)
            output = model(raw, channel_mask=channel_mask)
            probability = (
                output.expert_probabilities.mean(dim=1)
                if uniform_experts
                else output.probability
            )
            labels_all.append(labels.detach().cpu())
            probabilities_all.append(probability.detach().cpu())
            metadata_all.extend(dict(item) for item in (metadata or [{}] * labels.numel()))
    if not labels_all:
        raise ValueError("loader yielded no samples")
    return (
        torch.cat(labels_all).numpy(),
        torch.cat(probabilities_all).numpy(),
        metadata_all,
    )


def evaluate_probabilities(
    labels: Any,
    probabilities: Any,
    metadata: list[dict[str, Any]],
    *,
    threshold: float,
    alarm_policy: AlarmPolicy | None = None,
) -> EpochResult:
    labels_array = np.asarray(labels, dtype=np.float64).reshape(-1)
    probabilities_array = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    clipped = np.clip(probabilities_array, 1e-7, 1.0 - 1e-7)
    loss = float(
        -np.mean(labels_array * np.log(clipped) + (1.0 - labels_array) * np.log(1.0 - clipped))
    )
    policy = (
        replace(alarm_policy, threshold=threshold)
        if alarm_policy is not None
        else AlarmPolicy(threshold=threshold)
    )
    accumulator = EventMetricAccumulator(policy)
    accumulator.update(torch.as_tensor(probabilities_array), metadata)
    return EpochResult(
        loss=loss,
        metrics=binary_window_metrics(labels_array, probabilities_array, threshold=threshold),
        event_metrics=accumulator.compute(),
        router_diagnostics={},
        samples=int(labels_array.size),
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str | torch.device) -> torch.device:
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return resolved


def configure_stage(model: HeterogeneousSoftMoE, stage: Stage) -> list[nn.Parameter]:
    if stage not in {"experts", "router", "joint"}:
        raise ValueError(f"unsupported training stage: {stage}")
    expert_trainable = stage in {"experts", "joint"}
    router_trainable = stage in {"router", "joint"}
    for parameter in model.experts.parameters():
        parameter.requires_grad_(expert_trainable)
    for parameter in model.router.parameters():
        parameter.requires_grad_(router_trainable)
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def _prepare_batch(
    batch: Batch,
    device: torch.device,
    normalizer: RobustChannelNormalizer | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, Any]:
    if "raw" not in batch or "label" not in batch:
        raise KeyError("each batch must contain raw and label")
    raw = torch.as_tensor(batch["raw"], dtype=torch.float32, device=device)
    label = torch.as_tensor(batch["label"], dtype=torch.float32, device=device).reshape(-1)
    if raw.ndim != 3 or raw.shape[0] != label.shape[0]:
        raise ValueError("raw must be [B,C,T] and label must contain one value per example")
    mask_value = batch.get("channel_mask")
    channel_mask = (
        None
        if mask_value is None
        else torch.as_tensor(mask_value, dtype=torch.float32, device=device)
    )
    if normalizer is not None:
        raw = normalizer(raw, channel_mask)
    return raw, label, channel_mask, batch.get("metadata")


def compute_training_loss(
    output: Any,
    labels: torch.Tensor,
    loss_config: LossConfig,
    stage: Stage,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    pos_weight = (
        None
        if loss_config.positive_class_weight is None
        else labels.new_tensor(loss_config.positive_class_weight)
    )
    expert_targets = labels.unsqueeze(1).expand_as(output.expert_logits)
    expert_loss = nn.functional.binary_cross_entropy_with_logits(
        output.expert_logits, expert_targets, pos_weight=pos_weight
    )
    mixture_loss = nn.functional.binary_cross_entropy_with_logits(
        output.logits, labels, pos_weight=pos_weight
    )
    if stage == "experts":
        loss = expert_loss
    else:
        loss = mixture_loss
        if stage == "joint":
            loss = loss + loss_config.expert_loss_weight * expert_loss
        loss = loss + loss_config.load_balance_weight * output.load_balance_loss
        # A positive entropy weight discourages premature collapse by maximizing entropy.
        loss = loss - loss_config.entropy_weight * output.router_entropy
    return loss, {
        "mixture_bce": mixture_loss.detach(),
        "expert_bce": expert_loss.detach(),
        "load_balance": output.load_balance_loss.detach(),
        "router_entropy": output.router_entropy.detach(),
    }


def run_epoch(
    model: HeterogeneousSoftMoE,
    loader: BatchLoader,
    *,
    device: str | torch.device = "cpu",
    optimizer: torch.optim.Optimizer | None = None,
    normalizer: RobustChannelNormalizer | None = None,
    loss_config: LossConfig | None = None,
    stage: Stage = "joint",
    threshold: float = 0.5,
    alarm_policy: AlarmPolicy | None = None,
    gradient_clip_norm: float | None = None,
) -> EpochResult:
    device = resolve_device(device)
    training = optimizer is not None
    model.train(training)
    if stage == "router" and training:
        model.experts.eval()
    loss_config = loss_config or LossConfig()
    labels_all: list[torch.Tensor] = []
    probabilities_all: list[torch.Tensor] = []
    total_loss = 0.0
    total_samples = 0
    router_importance = None
    router_entropy = effective_experts = max_weight = 0.0
    event_accumulator = EventMetricAccumulator(
        alarm_policy or AlarmPolicy(threshold=threshold)
    )
    for batch in loader:
        raw, labels, channel_mask, metadata = _prepare_batch(batch, device, normalizer)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            output = model(raw, channel_mask=channel_mask)
            loss, _ = compute_training_loss(output, labels, loss_config, stage)
            if training:
                loss.backward()
                if gradient_clip_norm is not None:
                    nn.utils.clip_grad_norm_(
                        [parameter for parameter in model.parameters() if parameter.requires_grad],
                        gradient_clip_norm,
                    )
                optimizer.step()
        batch_size = labels.numel()
        total_samples += batch_size
        total_loss += float(loss.detach()) * batch_size
        probability = (
            output.expert_probabilities.mean(dim=1)
            if stage == "experts"
            else output.probability
        )
        labels_all.append(labels.detach().cpu())
        probabilities_all.append(probability.detach().cpu())
        event_accumulator.update(probability, metadata)
        importance = output.diagnostics["expert_importance"].detach().cpu() * batch_size
        router_importance = importance if router_importance is None else router_importance + importance
        router_entropy += float(output.diagnostics["normalized_entropy"].detach()) * batch_size
        effective_experts += float(output.diagnostics["effective_experts"].detach()) * batch_size
        max_weight += float(output.diagnostics["max_router_weight"].detach()) * batch_size
    if total_samples == 0:
        raise ValueError("loader yielded no samples")
    labels_array = torch.cat(labels_all).numpy()
    probabilities_array = torch.cat(probabilities_all).numpy()
    metrics = binary_window_metrics(labels_array, probabilities_array, threshold=threshold)
    assert router_importance is not None
    router_diagnostics = {
        "expert_importance": (router_importance / total_samples).tolist(),
        "normalized_entropy": router_entropy / total_samples,
        "effective_experts": effective_experts / total_samples,
        "max_router_weight": max_weight / total_samples,
    }
    return EpochResult(
        loss=total_loss / total_samples,
        metrics=metrics,
        event_metrics=event_accumulator.compute(),
        router_diagnostics=router_diagnostics,
        samples=total_samples,
    )


def _metric_value(result: EpochResult, metric: str) -> float:
    namespace, _, name = metric.partition(".")
    if name:
        source = result.event_metrics if namespace == "event" else result.metrics
        value = source.get(name, math.nan)
    else:
        value = result.metrics.get(metric, math.nan)
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"validation selection metric {metric!r} is undefined")
    return value


def fit_model(
    model: HeterogeneousSoftMoE,
    model_config: ModelConfig,
    train_loader: BatchLoader,
    validation_loader: BatchLoader,
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    fit_config: FitConfig | None = None,
    loss_config: LossConfig | None = None,
    normalizer: RobustChannelNormalizer | None = None,
    preprocessing: Mapping[str, Any] | None = None,
    test_loader: BatchLoader | None = None,
    alarm_policy: AlarmPolicy | None = None,
    training_metadata: Mapping[str, Any] | None = None,
) -> FitResult:
    """Fit with validation-only selection, then optionally evaluate test once."""

    fit_config = fit_config or FitConfig()
    loss_config = loss_config or LossConfig()
    seed_everything(fit_config.seed)
    device = resolve_device(device)
    model.to(device)
    parameters = configure_stage(model, fit_config.stage)
    if not parameters:
        raise ValueError("training stage selected no trainable parameters")
    optimizer = torch.optim.AdamW(
        parameters, lr=fit_config.learning_rate, weight_decay=fit_config.weight_decay
    )
    maximize = fit_config.selection_mode == "max"
    best_value = -math.inf if maximize else math.inf
    best_epoch = -1
    patience_used = 0
    history: list[dict[str, Any]] = []
    preprocessing_state = dict(preprocessing or {})
    preprocessing_state.setdefault(
        "signal_transform",
        {
            "name": "butterworth_bandpass",
            "low_hz": 0.5,
            "high_hz": 45.0,
            "order": 4,
            "zero_phase": True,
            "context_seconds": 10.0,
            "edge_mode": "reflect",
        },
    )
    preprocessing_state.setdefault("sample_rate_hz", model_config.sample_rate_hz)
    preprocessing_state.setdefault(
        "normalization",
        "train_only_channel_robust_zscore" if normalizer is not None else "none",
    )
    if normalizer is not None:
        preprocessing_state["normalizer_state"] = normalizer.state_dict()

    for epoch in range(1, fit_config.epochs + 1):
        train_result = run_epoch(
            model,
            train_loader,
            device=device,
            optimizer=optimizer,
            normalizer=normalizer,
            loss_config=loss_config,
            stage=fit_config.stage,
            threshold=fit_config.threshold,
            alarm_policy=alarm_policy,
            gradient_clip_norm=fit_config.gradient_clip_norm,
        )
        validation_result = run_epoch(
            model,
            validation_loader,
            device=device,
            normalizer=normalizer,
            loss_config=loss_config,
            stage=fit_config.stage,
            threshold=fit_config.threshold,
            alarm_policy=alarm_policy,
        )
        try:
            selection_value = _metric_value(validation_result, fit_config.selection_metric)
            selection_fallback = None
        except ValueError:
            if fit_config.selection_metric not in {"auroc", "auprc"}:
                raise
            selection_value = -validation_result.loss if maximize else validation_result.loss
            selection_fallback = "validation_loss_single_class"
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_result.loss,
                "validation_loss": validation_result.loss,
                "train_metrics": train_result.metrics,
                "validation_metrics": validation_result.metrics,
                "validation_event_metrics": validation_result.event_metrics,
                "router_diagnostics": validation_result.router_diagnostics,
                "selection_fallback": selection_fallback,
            }
        )
        improved = selection_value > best_value if maximize else selection_value < best_value
        if improved:
            best_value = selection_value
            best_epoch = epoch
            patience_used = 0
            checkpoint = make_checkpoint(
                model_config=model_config.to_dict(),
                model_state=model.state_dict(),
                preprocessing=preprocessing_state,
                decision={
                    "threshold": fit_config.threshold,
                    "alarm_policy": asdict(alarm_policy or AlarmPolicy(threshold=fit_config.threshold)),
                },
                training={
                    **dict(training_metadata or {}),
                    "epoch": epoch,
                    "stage": fit_config.stage,
                    "fit_config": asdict(fit_config),
                    "loss_config": asdict(loss_config),
                    "selection_split": "validation",
                    "test_used_for_selection": False,
                },
                metrics={
                    "validation": asdict(validation_result),
                    "selection_metric": fit_config.selection_metric,
                    "selection_value": selection_value,
                },
                optimizer_state=optimizer.state_dict(),
            )
            save_checkpoint(checkpoint_path, checkpoint)
        else:
            patience_used += 1
        if fit_config.progress or os.environ.get(
            "EPILEPSY_TRAIN_PROGRESS", ""
        ).lower() in {"1", "true", "yes", "on"}:
            print(
                f"[train] stage={fit_config.stage} epoch={epoch}/{fit_config.epochs} "
                f"train_loss={train_result.loss:.6f} "
                f"validation_loss={validation_result.loss:.6f} "
                f"{fit_config.selection_metric}={selection_value:.6f} "
                f"best={best_value:.6f} patience={patience_used}/{fit_config.patience}",
                flush=True,
            )
        if not improved:
            if patience_used >= fit_config.patience:
                break
    if best_epoch < 0:
        raise RuntimeError("training did not produce a valid validation checkpoint")

    best_checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    model.load_state_dict(best_checkpoint["model_state"])
    validation_labels, validation_probabilities, validation_metadata = predict_probabilities(
        model,
        validation_loader,
        device=device,
        normalizer=normalizer,
        uniform_experts=fit_config.stage == "experts",
    )
    threshold = select_threshold(validation_labels, validation_probabilities)
    validation_result = evaluate_probabilities(
        validation_labels,
        validation_probabilities,
        validation_metadata,
        threshold=threshold,
        alarm_policy=alarm_policy,
    )
    # Test is deliberately evaluated only after selection has finished and the
    # best validation checkpoint has been restored.
    test_result = (
        evaluate_probabilities(
            *predict_probabilities(
                model,
                test_loader,
                device=device,
                normalizer=normalizer,
                uniform_experts=fit_config.stage == "experts",
            ),
            threshold=threshold,
            alarm_policy=alarm_policy,
        )
        if test_loader is not None
        else None
    )
    best_checkpoint["decision"]["threshold"] = threshold
    best_checkpoint["metrics"]["validation"] = asdict(validation_result)
    best_checkpoint["metrics"]["threshold_selection"] = {
        "split": "validation",
        "metric": "f1_then_sensitivity_then_higher_threshold",
        "threshold": threshold,
    }
    save_checkpoint(checkpoint_path, best_checkpoint)
    return FitResult(
        checkpoint_path=Path(checkpoint_path).resolve(),
        best_epoch=best_epoch,
        best_validation_metric=best_value,
        history=history,
        validation=validation_result,
        test=test_result,
    )


def fit_fixed_epochs(
    model: HeterogeneousSoftMoE,
    model_config: ModelConfig,
    train_loader: BatchLoader,
    checkpoint_path: str | Path,
    *,
    selected_validation: EpochResult,
    decision_threshold: float,
    device: str | torch.device = "cpu",
    fit_config: FitConfig | None = None,
    loss_config: LossConfig | None = None,
    normalizer: RobustChannelNormalizer | None = None,
    preprocessing: Mapping[str, Any] | None = None,
    test_loader: BatchLoader | None = None,
    alarm_policy: AlarmPolicy | None = None,
    training_metadata: Mapping[str, Any] | None = None,
) -> FitResult:
    """Refit for a validation-selected epoch count without further selection."""

    fit_config = fit_config or FitConfig()
    if fit_config.epochs < 1:
        raise ValueError("fixed refit requires at least one epoch")
    loss_config = loss_config or LossConfig()
    seed_everything(fit_config.seed)
    resolved_device = resolve_device(device)
    model.to(resolved_device)
    parameters = configure_stage(model, fit_config.stage)
    optimizer = torch.optim.AdamW(
        parameters, lr=fit_config.learning_rate, weight_decay=fit_config.weight_decay
    )
    history: list[dict[str, Any]] = []
    for epoch in range(1, fit_config.epochs + 1):
        train_result = run_epoch(
            model,
            train_loader,
            device=resolved_device,
            optimizer=optimizer,
            normalizer=normalizer,
            loss_config=loss_config,
            stage=fit_config.stage,
            threshold=decision_threshold,
            alarm_policy=alarm_policy,
            gradient_clip_norm=fit_config.gradient_clip_norm,
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_result.loss,
                "train_metrics": train_result.metrics,
                "fixed_epoch_refit": True,
            }
        )
        if fit_config.progress:
            print(
                f"[train] stage={fit_config.stage} refit_epoch={epoch}/{fit_config.epochs} "
                f"train_loss={train_result.loss:.6f}",
                flush=True,
            )

    preprocessing_state = dict(preprocessing or {})
    preprocessing_state.setdefault("sample_rate_hz", model_config.sample_rate_hz)
    preprocessing_state.setdefault(
        "signal_transform",
        {
            "name": "butterworth_bandpass",
            "low_hz": 0.5,
            "high_hz": 45.0,
            "order": 4,
            "zero_phase": True,
            "context_seconds": 10.0,
            "edge_mode": "reflect",
        },
    )
    preprocessing_state.setdefault(
        "normalization",
        "train_only_channel_robust_zscore" if normalizer is not None else "none",
    )
    if normalizer is not None:
        preprocessing_state["normalizer_state"] = normalizer.state_dict()
    policy = (
        replace(alarm_policy, threshold=decision_threshold)
        if alarm_policy is not None
        else AlarmPolicy(threshold=decision_threshold)
    )
    checkpoint = make_checkpoint(
        model_config=model_config.to_dict(),
        model_state=model.state_dict(),
        preprocessing=preprocessing_state,
        decision={"threshold": decision_threshold, "alarm_policy": asdict(policy)},
        training={
            **dict(training_metadata or {}),
            "epoch": fit_config.epochs,
            "stage": fit_config.stage,
            "fit_config": asdict(fit_config),
            "loss_config": asdict(loss_config),
            "selection_split": "validation",
            "test_used_for_selection": False,
            "fixed_epoch_refit": True,
        },
        metrics={"validation": asdict(selected_validation)},
        optimizer_state=optimizer.state_dict(),
    )
    save_checkpoint(checkpoint_path, checkpoint)
    test_result = (
        evaluate_probabilities(
            *predict_probabilities(
                model,
                test_loader,
                device=resolved_device,
                normalizer=normalizer,
                uniform_experts=fit_config.stage == "experts",
            ),
            threshold=decision_threshold,
            alarm_policy=alarm_policy,
        )
        if test_loader is not None
        else None
    )
    return FitResult(
        checkpoint_path=Path(checkpoint_path).resolve(),
        best_epoch=fit_config.epochs,
        best_validation_metric=math.nan,
        history=history,
        validation=selected_validation,
        test=test_result,
    )
