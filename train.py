#!/usr/bin/env python3
"""Independent-expert target-adaptive or case-ID LOSO training entry point.

The dataset layer is injected as a dotted callable so this module stays usable
with generated CHB-MIT window manifests and future datasets. The callable is
invoked with supported keyword arguments from ``config``, ``patient_id``, and
``fold_index`` and returns the protocol-specific stage loaders.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Mapping

from epilepsy.models import ModelConfig
from epilepsy.data import load_loso_folds, load_target_adaptive_folds
from epilepsy.training import (
    AlarmPolicy,
    FitConfig,
    LossConfig,
    train_independent_fold,
    train_target_adaptive_fold,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def _load_config(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    text = source.read_text(encoding="utf-8")
    if source.suffix.lower() == ".json":
        payload = json.loads(text)
    else:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("PyYAML is required for non-JSON configuration") from exc
        payload = yaml.safe_load(text)
    if not isinstance(payload, Mapping):
        raise ValueError("training config root must be a mapping")
    return dict(payload)


def _import_callable(specification: str) -> Callable[..., Any]:
    module_name, separator, attribute_name = specification.partition(":")
    if not separator:
        module_name, separator, attribute_name = specification.rpartition(".")
    if not module_name or not attribute_name:
        raise ValueError("loader factory must use module:function syntax")
    function = getattr(importlib.import_module(module_name), attribute_name)
    if not callable(function):
        raise TypeError(f"configured loader factory is not callable: {specification}")
    return function


def _call_supported(function: Callable[..., Any], **kwargs: Any) -> Any:
    signature = inspect.signature(function)
    if any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    ):
        return function(**kwargs)
    return function(**{key: value for key, value in kwargs.items() if key in signature.parameters})


def _fit_config(values: Mapping[str, Any], *, stage: str, epochs_key: str) -> FitConfig:
    epochs = int(values.get(epochs_key, values.get("epochs", 50)))
    selection_metric = str(values.get("selection_metric", "validation_auprc"))
    selection_metric = selection_metric.removeprefix("validation_").replace(
        "validation.", ""
    )
    return FitConfig(
        epochs=epochs,
        patience=int(values.get("patience", 10)),
        learning_rate=float(values.get("learning_rate", 1e-3)),
        weight_decay=float(values.get("weight_decay", 1e-4)),
        threshold=float(values.get("decision_threshold", 0.5)),
        selection_metric=selection_metric,
        selection_mode=str(values.get("selection_mode", "max")),  # type: ignore[arg-type]
        gradient_clip_norm=values.get("gradient_clip_norm", 5.0),
        stage=stage,  # type: ignore[arg-type]
        seed=int(values.get("seed", 42)),
        progress=bool(values.get("progress", False)),
    )


def _resolve_training_targets(
    args: argparse.Namespace, config: Mapping[str, Any]
) -> list[tuple[str, int]]:
    """Resolve explicit targets or every test case in a LOSO manifest."""

    patients = list(args.patient or [])
    if args.all_folds:
        if patients:
            raise ValueError("--all-folds cannot be combined with --patient")
        dataset_config = dict(config.get("dataset") or {})
        folds_value = dataset_config.get("folds_path") or "artifacts/chbmit_loso_folds.json"
        folds_path = Path(folds_value).expanduser()
        if not folds_path.is_absolute():
            folds_path = (PROJECT_ROOT / folds_path).resolve()
        mode = str((config.get("protocol") or {}).get("mode", "case_id_loso"))
        if mode == "target_adaptive_24case":
            payload = load_target_adaptive_folds(folds_path)
            return [
                (str(fold["target_case_id"]), int(fold["fold_index"]))
                for fold in payload["folds"]
            ]
        payload = load_loso_folds(folds_path)
        return [
            (str(fold["test_case_id"]), int(fold["fold_index"]))
            for fold in payload["folds"]
        ]
    if not patients:
        raise ValueError("one or more --patient values or --all-folds is required")
    return [(patient_id, int(args.fold_index)) for patient_id in patients]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default=str(PROJECT_ROOT / "configs" / "epilepsy_config.json")
    )
    parser.add_argument(
        "--loader-factory",
        default=None,
        help="Callable returning protocol-specific stage DataLoaders.",
    )
    target_group = parser.add_mutually_exclusive_group(required=True)
    target_group.add_argument("--patient", action="append")
    target_group.add_argument(
        "--all-folds",
        action="store_true",
        help="Train every fold listed by config.dataset.folds_path.",
    )
    parser.add_argument("--fold-index", type=int, default=0)
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "artifacts" / "checkpoints"))
    parser.add_argument("--dataset-root", type=Path, help="Override config.dataset.root.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--expert-epochs", type=int, default=None)
    parser.add_argument("--router-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--no-normalizer", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = _load_config(args.config)
    if args.dataset_root is not None:
        dataset = dict(config.get("dataset") or {})
        dataset["root"] = str(args.dataset_root.expanduser().resolve())
        config["dataset"] = dataset
    training_values = dict(config.get("training") or {})
    if args.expert_epochs is not None:
        training_values["expert_epochs"] = args.expert_epochs
    if args.router_epochs is not None:
        training_values["router_epochs"] = args.router_epochs
    if args.batch_size is not None:
        if args.batch_size < 1:
            raise ValueError("--batch-size must be positive")
        training_values["batch_size"] = args.batch_size
    if args.num_workers is not None:
        if args.num_workers < 0:
            raise ValueError("--num-workers cannot be negative")
        training_values["num_workers"] = args.num_workers
    device = str(args.device or training_values.get("device") or "cpu")
    protocol = dict(config.get("protocol") or {})
    alarm_policy = AlarmPolicy(
        threshold=float(training_values.get("decision_threshold", 0.5)),
        sph_seconds=float(protocol.get("sph_seconds", 300)),
        sop_seconds=float(protocol.get("sop_seconds", 1800)),
        refractory_seconds=training_values.get("refractory_seconds"),
    )
    model_config = ModelConfig.from_dict(config)
    expert_config = _fit_config(training_values, stage="experts", epochs_key="expert_epochs")
    router_config = _fit_config(training_values, stage="router", epochs_key="router_epochs")
    loss_config = LossConfig(
        expert_loss_weight=float(training_values.get("expert_loss_weight", 0.25)),
        load_balance_weight=float(training_values.get("load_balance_weight", 0.01)),
        entropy_weight=float(training_values.get("entropy_weight", 0.0)),
        positive_class_weight=training_values.get("positive_class_weight"),
    )
    loader_specification = str(
        args.loader_factory
        or training_values.get("loader_factory")
        or "epilepsy.training:build_patient_loaders"
    )
    external_factory = _import_callable(loader_specification)

    def loader_factory(patient_id: str, fold_index: int):  # type: ignore[no-untyped-def]
        loaders = _call_supported(
            external_factory,
            config=config,
            patient_id=patient_id,
            fold_index=fold_index,
            batch_size=int(training_values.get("batch_size", 16)),
            num_workers=int(training_values.get("num_workers", 0)),
        )
        if not isinstance(loaders, Mapping):
            raise TypeError("loader factory must return a mapping of split names to loaders")
        return loaders

    channel_names = (config.get("channels") or {}).get("names")
    summaries = []
    output = Path(args.output_dir).expanduser().resolve() / "training_summary.json"
    targets = _resolve_training_targets(args, config)
    for patient_id, current_fold_index in targets:
        print(
            f"[train] patient={patient_id} fold={current_fold_index} status=starting",
            flush=True,
        )
        common_training = dict(
            patient_id=patient_id,
            fold_index=current_fold_index,
            loader_factory=loader_factory,
            output_dir=args.output_dir,
            model_config=model_config,
            expert_fit_config=expert_config,
            router_fit_config=router_config,
            loss_config=loss_config,
            alarm_policy=alarm_policy,
            device=device,
            channel_names=channel_names,
            fit_normalizer=not args.no_normalizer,
        )
        if str(protocol.get("mode")) == "target_adaptive_24case":
            result = train_target_adaptive_fold(**common_training)
        else:
            result = train_independent_fold(
                **common_training,
                protocol=str(protocol.get("mode") or "case_id_loso"),
            )
        expert_summaries = {
            name: {
                "checkpoint": str(expert_result.checkpoint_path),
                "best_epoch": expert_result.best_epoch,
                "executed_epochs": len(expert_result.history),
                "history": expert_result.history,
                "validation": asdict(expert_result.validation),
                "test": asdict(expert_result.test) if expert_result.test else None,
            }
            for name, expert_result in result.experts.items()
        }
        summaries.append(
            {
                "patient_id": patient_id,
                "fold_index": current_fold_index,
                "protocol": str(protocol.get("mode") or "case_id_loso"),
                "target_tier": result.tier,
                "experts": expert_summaries,
                "uniform_ensemble": {
                    "threshold": result.uniform.threshold,
                    "validation": asdict(result.uniform.validation),
                    "test": asdict(result.uniform.test),
                },
                "moe": {
                    "checkpoint": str(result.router.checkpoint_path),
                    "best_epoch": result.router.best_epoch,
                    "executed_epochs": len(result.router.history),
                    "history": result.router.history,
                    "validation": asdict(result.router.validation),
                    "test": asdict(result.router.test) if result.router.test else None,
                },
            }
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary_output = output.with_suffix(output.suffix + ".tmp")
        temporary_output.write_text(
            json.dumps(summaries, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary_output.replace(output)
        print(
            f"[train] patient={patient_id} fold={current_fold_index} status=complete "
            f"checkpoint={result.router.checkpoint_path}",
            flush=True,
        )
    print(json.dumps({"status": "ok", "summary": str(output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
