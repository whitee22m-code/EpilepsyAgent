"""Protocol-neutral independent-expert and frozen-router fold training."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

import torch

from epilepsy.features import RobustChannelNormalizer
from epilepsy.models import (
    ModelConfig,
    assemble_moe_from_expert_checkpoints,
    build_single_expert_model,
)

from .engine import (
    BatchLoader,
    EpochResult,
    FitConfig,
    FitResult,
    LossConfig,
    evaluate_probabilities,
    fit_fixed_epochs,
    fit_model,
    predict_probabilities,
    seed_everything,
    select_threshold,
)
from .metrics import AlarmPolicy
from .checkpoint import load_checkpoint


class PatientLoaderFactory(Protocol):
    def __call__(self, patient_id: str, fold_index: int) -> Mapping[str, BatchLoader]: ...


@dataclass(frozen=True)
class PatientFold:
    patient_id: str
    fold_index: int = 0

    @property
    def name(self) -> str:
        return f"{self.patient_id}_fold{self.fold_index:02d}"


@dataclass
class EnsembleResult:
    threshold: float
    validation: EpochResult
    test: EpochResult


@dataclass
class IndependentFoldResult:
    patient_id: str
    fold_index: int
    experts: dict[str, FitResult]
    uniform: EnsembleResult
    router: FitResult
    tier: str | None = None


def _normalizer(
    loader: BatchLoader,
    *,
    enabled: bool,
    seed: int,
) -> RobustChannelNormalizer | None:
    return RobustChannelNormalizer(fit_seed=seed).fit(loader) if enabled else None


def _preprocessing(
    config: ModelConfig,
    normalizer: RobustChannelNormalizer | None,
    channel_names: list[str] | tuple[str, ...] | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "normalization": "train_only_channel_robust_zscore" if normalizer else "none",
        "signal_transform": {
            "name": "butterworth_bandpass",
            "low_hz": 0.5,
            "high_hz": 45.0,
            "order": 4,
            "zero_phase": True,
            "context_seconds": 10.0,
            "edge_mode": "reflect",
        },
        "sample_rate_hz": config.sample_rate_hz,
    }
    if channel_names is not None:
        payload["channel_names"] = list(channel_names)
    return payload


def train_independent_fold(
    *,
    patient_id: str,
    fold_index: int,
    loader_factory: PatientLoaderFactory,
    output_dir: str | Path,
    model_config: ModelConfig | Mapping[str, Any] | None = None,
    expert_fit_config: FitConfig | None = None,
    router_fit_config: FitConfig | None = None,
    loss_config: LossConfig | None = None,
    alarm_policy: AlarmPolicy | None = None,
    device: str = "cpu",
    channel_names: list[str] | tuple[str, ...] | None = None,
    fit_normalizer: bool = True,
    protocol: str = "case_id_loso",
) -> IndependentFoldResult:
    """Train every expert separately, then a router over frozen checkpoints."""

    config = (
        model_config
        if isinstance(model_config, ModelConfig)
        else ModelConfig.from_dict(model_config)
    )
    if channel_names is not None and len(channel_names) != config.in_channels:
        raise ValueError("channel_names length must equal model in_channels")
    expert_config = expert_fit_config or FitConfig(stage="experts")
    expert_config = replace(expert_config, stage="experts")
    router_config = router_fit_config or FitConfig(stage="router")
    router_config = replace(router_config, stage="router")
    seed_everything(expert_config.seed + int(fold_index))
    loaders = loader_factory(patient_id, int(fold_index))
    missing = {"train", "validation", "test"}.difference(loaders)
    if missing:
        raise ValueError(f"loader factory is missing splits: {sorted(missing)}")
    train_stats = loaders.get("train_stats", loaders["train"])
    destination = (
        Path(output_dir).expanduser().resolve()
        / f"{patient_id}_fold{int(fold_index):02d}"
    )

    expert_results: dict[str, FitResult] = {}
    expert_paths: dict[str, Path] = {}
    for ordinal, expert_name in enumerate(config.experts):
        single_config = replace(config, experts=(expert_name,))
        current_fit = replace(expert_config, seed=expert_config.seed + ordinal)
        normalizer = _normalizer(
            train_stats,
            enabled=fit_normalizer,
            seed=current_fit.seed + int(fold_index),
        )
        model = build_single_expert_model(single_config, expert_name)
        path = destination / "experts" / expert_name / "best.pt"
        result = fit_model(
            model,
            single_config,
            loaders["train"],
            loaders["validation"],
            path,
            device=device,
            fit_config=current_fit,
            loss_config=loss_config,
            normalizer=normalizer,
            preprocessing=_preprocessing(single_config, normalizer, channel_names),
            test_loader=loaders["test"],
            alarm_policy=alarm_policy,
            training_metadata={
                "expert_name": expert_name,
                "protocol": protocol,
                "fold_id": f"{patient_id}_fold{int(fold_index):02d}",
            },
        )
        expert_results[expert_name] = result
        expert_paths[expert_name] = path

    model = assemble_moe_from_expert_checkpoints(config, expert_paths, map_location=device)
    router_normalizer = _normalizer(
        train_stats,
        enabled=fit_normalizer,
        seed=router_config.seed + int(fold_index),
    )
    validation_predictions = predict_probabilities(
        model,
        loaders["validation"],
        device=device,
        normalizer=router_normalizer,
        uniform_experts=True,
    )
    uniform_threshold = select_threshold(
        validation_predictions[0], validation_predictions[1]
    )
    uniform_validation = evaluate_probabilities(
        *validation_predictions,
        threshold=uniform_threshold,
        alarm_policy=alarm_policy,
    )
    uniform_test = evaluate_probabilities(
        *predict_probabilities(
            model,
            loaders["test"],
            device=device,
            normalizer=router_normalizer,
            uniform_experts=True,
        ),
        threshold=uniform_threshold,
        alarm_policy=alarm_policy,
    )
    uniform_result = EnsembleResult(
        threshold=uniform_threshold,
        validation=uniform_validation,
        test=uniform_test,
    )

    expert_snapshot = {
        key: value.detach().cpu().clone()
        for key, value in model.experts.state_dict().items()
    }
    router_result = fit_model(
        model,
        config,
        loaders["train"],
        loaders["validation"],
        destination / "moe" / "best.pt",
        device=device,
        fit_config=router_config,
        loss_config=loss_config,
        normalizer=router_normalizer,
        preprocessing=_preprocessing(config, router_normalizer, channel_names),
        test_loader=loaders["test"],
        alarm_policy=alarm_policy,
        training_metadata={
            "protocol": protocol,
            "fold_id": f"{patient_id}_fold{int(fold_index):02d}",
            "experts_frozen": True,
            "expert_checkpoints": {
                name: str(path.resolve()) for name, path in expert_paths.items()
            },
        },
    )
    for key, before in expert_snapshot.items():
        after = model.experts.state_dict()[key].detach().cpu()
        if not torch.equal(before, after):
            raise RuntimeError(f"router training changed frozen expert tensor {key}")
    return IndependentFoldResult(
        patient_id=patient_id,
        fold_index=int(fold_index),
        experts=expert_results,
        uniform=uniform_result,
        router=router_result,
        tier=None,
    )


def _checkpoint_threshold(result: FitResult) -> float:
    return float(load_checkpoint(result.checkpoint_path)["decision"]["threshold"])


def train_target_adaptive_fold(
    *,
    patient_id: str,
    fold_index: int,
    loader_factory: PatientLoaderFactory,
    output_dir: str | Path,
    model_config: ModelConfig | Mapping[str, Any] | None = None,
    expert_fit_config: FitConfig | None = None,
    router_fit_config: FitConfig | None = None,
    loss_config: LossConfig | None = None,
    alarm_policy: AlarmPolicy | None = None,
    device: str = "cpu",
    channel_names: list[str] | tuple[str, ...] | None = None,
    fit_normalizer: bool = True,
) -> IndependentFoldResult:
    """Run source pretraining and tier-specific target adaptation/refit."""

    config = (
        model_config
        if isinstance(model_config, ModelConfig)
        else ModelConfig.from_dict(model_config)
    )
    if channel_names is not None and len(channel_names) != config.in_channels:
        raise ValueError("channel_names length must equal model in_channels")
    expert_config = replace(
        expert_fit_config or FitConfig(stage="experts"), stage="experts"
    )
    router_config = replace(
        router_fit_config or FitConfig(stage="router"), stage="router"
    )
    loaders = loader_factory(patient_id, int(fold_index))
    base_required = {
        "source_selection",
        "source_development",
        "source_all",
        "test",
    }
    missing = base_required.difference(loaders)
    if missing:
        raise ValueError(f"target-adaptive loader is missing: {sorted(missing)}")
    if "target_validation" in loaders:
        tier = "A"
    elif "adaptation_refit" in loaders:
        tier = "B"
    else:
        tier = "C"
    if tier in {"A", "B"}:
        missing = {"adaptation_selection", "adaptation_refit"}.difference(loaders)
        if missing:
            raise ValueError(f"tier {tier} loader is missing: {sorted(missing)}")

    destination = (
        Path(output_dir).expanduser().resolve()
        / f"{patient_id}_fold{int(fold_index):02d}"
    )
    expert_results: dict[str, FitResult] = {}
    expert_paths: dict[str, Path] = {}
    for ordinal, expert_name in enumerate(config.experts):
        single_config = replace(config, experts=(expert_name,))
        current_fit = replace(expert_config, seed=expert_config.seed + ordinal)
        source_normalizer = _normalizer(
            loaders.get("source_selection_stats", loaders["source_selection"]),
            enabled=fit_normalizer,
            seed=current_fit.seed + int(fold_index),
        )
        selection_model = build_single_expert_model(single_config, expert_name)
        source_result = fit_model(
            selection_model,
            single_config,
            loaders["source_selection"],
            loaders["source_development"],
            destination / "selection" / expert_name / "source_pretrain.pt",
            device=device,
            fit_config=current_fit,
            loss_config=loss_config,
            normalizer=source_normalizer,
            preprocessing=_preprocessing(single_config, source_normalizer, channel_names),
            alarm_policy=alarm_policy,
            training_metadata={
                "expert_name": expert_name,
                "protocol": "target_adaptive_24case",
                "target_tier": tier,
                "phase": "source_pretrain_selection",
            },
        )
        final_path = destination / "experts" / expert_name / "best.pt"
        if tier == "A":
            adaptation_normalizer = _normalizer(
                loaders.get("adaptation_refit_stats", loaders["adaptation_refit"]),
                enabled=fit_normalizer,
                seed=current_fit.seed + int(fold_index) + 1000,
            )
            final_result = fit_model(
                selection_model,
                single_config,
                loaders["adaptation_refit"],
                loaders["target_validation"],
                final_path,
                device=device,
                fit_config=current_fit,
                loss_config=loss_config,
                normalizer=adaptation_normalizer,
                preprocessing=_preprocessing(
                    single_config, adaptation_normalizer, channel_names
                ),
                test_loader=loaders["test"],
                alarm_policy=alarm_policy,
                training_metadata={
                    "expert_name": expert_name,
                    "protocol": "target_adaptive_24case",
                    "target_tier": tier,
                    "phase": "target_adaptation",
                    "source_pretrain_epoch": source_result.best_epoch,
                },
            )
        elif tier == "B":
            adaptation_selection_normalizer = _normalizer(
                loaders.get(
                    "adaptation_selection_stats", loaders["adaptation_selection"]
                ),
                enabled=fit_normalizer,
                seed=current_fit.seed + int(fold_index) + 1000,
            )
            adaptation_selection = fit_model(
                selection_model,
                single_config,
                loaders["adaptation_selection"],
                loaders["source_development"],
                destination / "selection" / expert_name / "adaptation.pt",
                device=device,
                fit_config=current_fit,
                loss_config=loss_config,
                normalizer=adaptation_selection_normalizer,
                preprocessing=_preprocessing(
                    single_config, adaptation_selection_normalizer, channel_names
                ),
                alarm_policy=alarm_policy,
                training_metadata={
                    "expert_name": expert_name,
                    "protocol": "target_adaptive_24case",
                    "target_tier": tier,
                    "phase": "adaptation_selection",
                },
            )
            final_normalizer = _normalizer(
                loaders.get("adaptation_refit_stats", loaders["adaptation_refit"]),
                enabled=fit_normalizer,
                seed=current_fit.seed + int(fold_index) + 2000,
            )
            final_model = build_single_expert_model(single_config, expert_name)
            fit_fixed_epochs(
                final_model,
                single_config,
                loaders["source_all"],
                destination / "selection" / expert_name / "source_refit.pt",
                selected_validation=source_result.validation,
                decision_threshold=_checkpoint_threshold(source_result),
                device=device,
                fit_config=replace(current_fit, epochs=source_result.best_epoch),
                loss_config=loss_config,
                normalizer=final_normalizer,
                preprocessing=_preprocessing(single_config, final_normalizer, channel_names),
                alarm_policy=alarm_policy,
                training_metadata={
                    "expert_name": expert_name,
                    "protocol": "target_adaptive_24case",
                    "target_tier": tier,
                    "phase": "source_refit",
                },
            )
            final_result = fit_fixed_epochs(
                final_model,
                single_config,
                loaders["adaptation_refit"],
                final_path,
                selected_validation=adaptation_selection.validation,
                decision_threshold=_checkpoint_threshold(adaptation_selection),
                device=device,
                fit_config=replace(
                    current_fit, epochs=adaptation_selection.best_epoch
                ),
                loss_config=loss_config,
                normalizer=final_normalizer,
                preprocessing=_preprocessing(single_config, final_normalizer, channel_names),
                test_loader=loaders["test"],
                alarm_policy=alarm_policy,
                training_metadata={
                    "expert_name": expert_name,
                    "protocol": "target_adaptive_24case",
                    "target_tier": tier,
                    "phase": "adaptation_refit",
                    "source_pretrain_epoch": source_result.best_epoch,
                    "adaptation_epoch": adaptation_selection.best_epoch,
                },
            )
        else:
            final_normalizer = _normalizer(
                loaders.get("source_all_stats", loaders["source_all"]),
                enabled=fit_normalizer,
                seed=current_fit.seed + int(fold_index) + 2000,
            )
            final_model = build_single_expert_model(single_config, expert_name)
            final_result = fit_fixed_epochs(
                final_model,
                single_config,
                loaders["source_all"],
                final_path,
                selected_validation=source_result.validation,
                decision_threshold=_checkpoint_threshold(source_result),
                device=device,
                fit_config=replace(current_fit, epochs=source_result.best_epoch),
                loss_config=loss_config,
                normalizer=final_normalizer,
                preprocessing=_preprocessing(single_config, final_normalizer, channel_names),
                test_loader=loaders["test"],
                alarm_policy=alarm_policy,
                training_metadata={
                    "expert_name": expert_name,
                    "protocol": "target_adaptive_24case",
                    "target_tier": tier,
                    "phase": "zero_shot_source_refit",
                },
            )
        expert_results[expert_name] = final_result
        expert_paths[expert_name] = final_path

    final_train_name = "adaptation_refit" if tier in {"A", "B"} else "source_all"
    validation_name = "target_validation" if tier == "A" else "source_development"
    final_normalizer = _normalizer(
        loaders.get(f"{final_train_name}_stats", loaders[final_train_name]),
        enabled=fit_normalizer,
        seed=router_config.seed + int(fold_index) + 3000,
    )
    assembled = assemble_moe_from_expert_checkpoints(config, expert_paths, map_location=device)
    uniform_validation_predictions = predict_probabilities(
        assembled,
        loaders[validation_name],
        device=device,
        normalizer=final_normalizer,
        uniform_experts=True,
    )
    uniform_threshold = select_threshold(
        uniform_validation_predictions[0], uniform_validation_predictions[1]
    )
    uniform = EnsembleResult(
        threshold=uniform_threshold,
        validation=evaluate_probabilities(
            *uniform_validation_predictions,
            threshold=uniform_threshold,
            alarm_policy=alarm_policy,
        ),
        test=evaluate_probabilities(
            *predict_probabilities(
                assembled,
                loaders["test"],
                device=device,
                normalizer=final_normalizer,
                uniform_experts=True,
            ),
            threshold=uniform_threshold,
            alarm_policy=alarm_policy,
        ),
    )

    router_metadata = {
        "protocol": "target_adaptive_24case",
        "target_tier": tier,
        "experts_frozen": True,
        "expert_checkpoints": {
            name: str(path.resolve()) for name, path in expert_paths.items()
        },
    }
    if tier == "A":
        router_result = fit_model(
            assembled,
            config,
            loaders["adaptation_refit"],
            loaders["target_validation"],
            destination / "moe" / "best.pt",
            device=device,
            fit_config=router_config,
            loss_config=loss_config,
            normalizer=final_normalizer,
            preprocessing=_preprocessing(config, final_normalizer, channel_names),
            test_loader=loaders["test"],
            alarm_policy=alarm_policy,
            training_metadata=router_metadata | {"phase": "target_adaptation"},
        )
    else:
        router_selection_train = (
            "adaptation_selection" if tier == "B" else "source_selection"
        )
        selection_normalizer = _normalizer(
            loaders.get(
                f"{router_selection_train}_stats", loaders[router_selection_train]
            ),
            enabled=fit_normalizer,
            seed=router_config.seed + int(fold_index) + 4000,
        )
        router_selection_model = assemble_moe_from_expert_checkpoints(
            config, expert_paths, map_location=device
        )
        router_selection = fit_model(
            router_selection_model,
            config,
            loaders[router_selection_train],
            loaders["source_development"],
            destination / "selection" / "moe_router.pt",
            device=device,
            fit_config=router_config,
            loss_config=loss_config,
            normalizer=selection_normalizer,
            preprocessing=_preprocessing(config, selection_normalizer, channel_names),
            alarm_policy=alarm_policy,
            training_metadata=router_metadata | {"phase": "router_selection"},
        )
        final_router_model = assemble_moe_from_expert_checkpoints(
            config, expert_paths, map_location=device
        )
        router_result = fit_fixed_epochs(
            final_router_model,
            config,
            loaders[final_train_name],
            destination / "moe" / "best.pt",
            selected_validation=router_selection.validation,
            decision_threshold=_checkpoint_threshold(router_selection),
            device=device,
            fit_config=replace(router_config, epochs=router_selection.best_epoch),
            loss_config=loss_config,
            normalizer=final_normalizer,
            preprocessing=_preprocessing(config, final_normalizer, channel_names),
            test_loader=loaders["test"],
            alarm_policy=alarm_policy,
            training_metadata=router_metadata | {"phase": "router_refit"},
        )
    return IndependentFoldResult(
        patient_id=patient_id,
        fold_index=int(fold_index),
        experts=expert_results,
        uniform=uniform,
        router=router_result,
        tier=tier,
    )


def train_patient_fold(
    fold: PatientFold,
    loader_factory: PatientLoaderFactory,
    output_dir: str | Path,
    **kwargs: Any,
) -> IndependentFoldResult:
    """Compatibility entry point using the new independent-expert lifecycle."""

    return train_independent_fold(
        patient_id=fold.patient_id,
        fold_index=fold.fold_index,
        loader_factory=loader_factory,
        output_dir=output_dir,
        **kwargs,
    )


PatientFoldResult = IndependentFoldResult
