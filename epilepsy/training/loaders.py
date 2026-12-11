"""Default PyTorch loader bridge for serialized CHB-MIT windows."""

from __future__ import annotations

import random
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from epilepsy.data import (
    build_loso_datasets,
    build_patient_datasets,
    build_target_adaptive_datasets,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _window_field(window: Any, name: str) -> Any:
    return window[name] if isinstance(window, Mapping) else getattr(window, name)


def case_class_weights(windows: Sequence[Any]) -> torch.Tensor:
    """Return normalized weights with equal case and observed-class mass."""

    if not windows:
        raise ValueError("cannot weight an empty window sequence")
    cell_counts = Counter(
        (str(_window_field(window, "case_id")), int(_window_field(window, "label")))
        for window in windows
    )
    labels_by_case: dict[str, set[int]] = {}
    for case_id, label in cell_counts:
        labels_by_case.setdefault(case_id, set()).add(label)
    case_count = len(labels_by_case)
    values = []
    for window in windows:
        case_id = str(_window_field(window, "case_id"))
        label = int(_window_field(window, "label"))
        values.append(
            1.0
            / case_count
            / len(labels_by_case[case_id])
            / cell_counts[(case_id, label)]
        )
    weights = torch.as_tensor(values, dtype=torch.float32)
    return weights / weights.sum()


def target_adaptation_weights(
    windows: Sequence[Any], target_case_id: str, target_fraction: float = 0.5
) -> torch.Tensor:
    """Reserve fixed sampling mass for target data and balance each partition."""

    target_fraction = float(target_fraction)
    if not 0.0 < target_fraction < 1.0:
        raise ValueError("target_fraction must be strictly between zero and one")
    target_indices = [
        index
        for index, window in enumerate(windows)
        if str(_window_field(window, "case_id")) == str(target_case_id)
    ]
    target_index_set = set(target_indices)
    source_indices = [index for index in range(len(windows)) if index not in target_index_set]
    if not target_indices or not source_indices:
        raise ValueError("adaptation weights require both source and target windows")
    result = torch.zeros(len(windows), dtype=torch.float32)
    source = case_class_weights([windows[index] for index in source_indices])
    target = case_class_weights([windows[index] for index in target_indices])
    result[source_indices] = source * (1.0 - target_fraction)
    result[target_indices] = target * target_fraction
    return result / result.sum()


def collate_window_batch(examples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Keep heterogeneous metadata as rows while stacking numeric model inputs."""

    if not examples:
        raise ValueError("cannot collate an empty batch")
    return {
        "raw": torch.stack(
            [torch.as_tensor(example["raw"], dtype=torch.float32) for example in examples]
        ),
        "label": torch.as_tensor([example["label"] for example in examples], dtype=torch.float32),
        "channel_mask": torch.stack(
            [
                torch.as_tensor(example["channel_mask"], dtype=torch.float32)
                for example in examples
            ]
        ),
        "metadata": [dict(example.get("metadata") or {}) for example in examples],
    }


def _seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _build_dataset_loaders(
    datasets: Mapping[str, Any],
    training_config: Mapping[str, Any],
    *,
    context: str,
    fold_index: int,
    batch_size: int,
    num_workers: int,
    allow_single_class_test: bool = False,
) -> dict[str, DataLoader]:
    for split, dataset in datasets.items():
        if len(dataset) == 0:
            raise ValueError(f"{context} has no {split} windows")
        labels = {int(window.label) for window in dataset.windows}
        if labels != {0, 1} and not (allow_single_class_test and split == "test"):
            label_names = ["preictal" if label else "interictal" for label in sorted(labels)]
            raise ValueError(
                f"{context} {split} split must contain both interictal and "
                f"preictal windows; found {label_names or 'no labels'}"
            )
    if bool(training_config.get("preload_in_memory", False)):
        preload_workers = int(training_config.get("preload_workers", max(num_workers, 1)))
        if preload_workers < 1:
            raise ValueError("training.preload_workers must be positive")
        for split, dataset in datasets.items():
            started = time.monotonic()
            last_reported = 0

            def report(completed: int, total: int, *, split_name: str = split) -> None:
                nonlocal last_reported
                report_every = max(1, min(500, total // 20 or 1))
                if completed == total or completed - last_reported >= report_every:
                    elapsed = time.monotonic() - started
                    print(
                        f"[data] {context} split={split_name} "
                        f"preloaded={completed}/{total} elapsed={elapsed:.1f}s",
                        flush=True,
                    )
                    last_reported = completed

            dataset.preload(max_workers=preload_workers, progress=report)
    seed = int(training_config.get("seed", 42)) + int(fold_index)
    generator = torch.Generator().manual_seed(seed)
    train_dataset = datasets["train"]
    sampler = None
    shuffle = True
    if bool(training_config.get("balanced_sampling", True)):
        labels = torch.as_tensor([window.label for window in train_dataset.windows])
        counts = torch.bincount(labels, minlength=2).clamp_min(1)
        weights = counts.float().reciprocal()[labels]
        sampler = WeightedRandomSampler(
            weights,
            num_samples=len(train_dataset),
            replacement=True,
            generator=generator,
        )
        shuffle = False
    common = {
        "batch_size": int(batch_size),
        "num_workers": int(num_workers),
        "collate_fn": collate_window_batch,
        "worker_init_fn": _seed_worker,
        "pin_memory": bool(training_config.get("pin_memory", False)),
    }
    repeated = {
        **common,
        "persistent_workers": int(num_workers) > 0,
    }
    return {
        "train": DataLoader(
            train_dataset,
            shuffle=shuffle,
            sampler=sampler,
            generator=generator,
            **repeated,
        ),
        "train_stats": DataLoader(train_dataset, shuffle=False, **common),
        "validation": DataLoader(datasets["validation"], shuffle=False, **repeated),
        "test": DataLoader(datasets["test"], shuffle=False, **repeated),
    }


def build_patient_loaders(
    config: Mapping[str, Any],
    patient_id: str,
    fold_index: int = 0,
    batch_size: int = 16,
    num_workers: int = 0,
) -> dict[str, DataLoader]:
    """Build deterministic patient-specific train/stat/validation/test loaders."""

    dataset_config = dict(config.get("dataset") or {})
    training_config = dict(config.get("training") or {})
    dataset_root = dataset_config.get("root")
    if not dataset_root:
        raise ValueError("config.dataset.root is required")
    window_index = (
        dataset_config.get("window_index_path")
        or dataset_config.get("windows_path")
        or "artifacts/chbmit_windows.json"
    )
    window_index_path = _project_path(window_index)
    if not window_index_path.is_file():
        raise FileNotFoundError(
            f"window index not found: {window_index_path}; run "
            "scripts/build_chbmit_manifest.py --windows-output first"
        )
    datasets = build_patient_datasets(dataset_root, window_index_path, patient_id)
    return _build_dataset_loaders(
        datasets,
        training_config,
        context=f"patient={patient_id}",
        fold_index=fold_index,
        batch_size=batch_size,
        num_workers=num_workers,
    )


def build_loso_loaders(
    config: Mapping[str, Any],
    patient_id: str,
    fold_index: int,
    batch_size: int = 16,
    num_workers: int = 0,
) -> dict[str, DataLoader]:
    """Build loaders for one recording-case LOSO outer fold."""

    dataset_config = dict(config.get("dataset") or {})
    training_config = dict(config.get("training") or {})
    dataset_root = dataset_config.get("root")
    if not dataset_root:
        raise ValueError("config.dataset.root is required")
    window_index_path = _project_path(
        dataset_config.get("window_index_path") or "artifacts/chbmit_loso_windows.json"
    )
    folds_path = _project_path(
        dataset_config.get("folds_path") or "artifacts/chbmit_loso_folds.json"
    )
    for label, path in (("window index", window_index_path), ("fold manifest", folds_path)):
        if not path.is_file():
            raise FileNotFoundError(
                f"LOSO {label} not found: {path}; run scripts/build_chbmit_loso.py first"
            )
    datasets = build_loso_datasets(
        dataset_root,
        window_index_path,
        folds_path,
        fold_index=fold_index,
        test_case_id=patient_id,
    )
    return _build_dataset_loaders(
        datasets,
        training_config,
        context=f"loso_fold={fold_index} test_patient={patient_id}",
        fold_index=fold_index,
        batch_size=batch_size,
        num_workers=num_workers,
        allow_single_class_test=True,
    )


def build_target_adaptive_loaders(
    config: Mapping[str, Any],
    patient_id: str,
    fold_index: int,
    batch_size: int = 16,
    num_workers: int = 0,
) -> dict[str, DataLoader]:
    """Build stage-specific loaders for one target-adaptive outer fold."""

    dataset_config = dict(config.get("dataset") or {})
    training_config = dict(config.get("training") or {})
    dataset_root = dataset_config.get("root")
    if not dataset_root:
        raise ValueError("config.dataset.root is required")
    chronological_path = _project_path(
        dataset_config.get("chronological_window_index_path")
        or "artifacts/chbmit_target_adaptive_windows.json"
    )
    corpus_path = _project_path(
        dataset_config.get("window_index_path") or "artifacts/chbmit_loso_windows.json"
    )
    folds_path = _project_path(
        dataset_config.get("folds_path")
        or "artifacts/chbmit_target_adaptive_folds.json"
    )
    for label, path in (
        ("chronological window index", chronological_path),
        ("corpus window index", corpus_path),
        ("fold manifest", folds_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"target-adaptive {label} not found: {path}")
    datasets = build_target_adaptive_datasets(
        dataset_root,
        chronological_path,
        corpus_path,
        folds_path,
        fold_index=fold_index,
        target_case_id=patient_id,
    )
    for name, dataset in datasets.items():
        if len(dataset) == 0:
            raise ValueError(f"target-adaptive fold {fold_index} has no {name} windows")

    if bool(training_config.get("preload_in_memory", False)):
        preload_workers = int(training_config.get("preload_workers", max(num_workers, 1)))
        if preload_workers < 1:
            raise ValueError("training.preload_workers must be positive")
        for name, dataset in datasets.items():
            started = time.monotonic()

            def report(completed: int, total: int, *, split_name: str = name) -> None:
                if completed == total:
                    print(
                        f"[data] target={patient_id} split={split_name} "
                        f"preloaded={completed}/{total} "
                        f"elapsed={time.monotonic() - started:.1f}s",
                        flush=True,
                    )

            dataset.preload(max_workers=preload_workers, progress=report)

    seed = int(training_config.get("seed", 42)) + int(fold_index)
    common = {
        "batch_size": int(batch_size),
        "num_workers": int(num_workers),
        "collate_fn": collate_window_batch,
        "worker_init_fn": _seed_worker,
        "pin_memory": bool(training_config.get("pin_memory", False)),
    }
    repeated = {**common, "persistent_workers": int(num_workers) > 0}
    training_names = {
        "source_selection",
        "source_all",
        "adaptation_selection",
        "adaptation_refit",
    }
    loaders: dict[str, DataLoader] = {}
    for offset, (name, dataset) in enumerate(datasets.items()):
        if name not in training_names:
            loaders[name] = DataLoader(dataset, shuffle=False, **repeated)
            continue
        generator = torch.Generator().manual_seed(seed + offset)
        sampler = None
        shuffle = True
        if bool(training_config.get("balanced_sampling", True)):
            if name.startswith("adaptation"):
                weights = target_adaptation_weights(
                    dataset.windows,
                    patient_id,
                    float(training_config.get("target_batch_fraction", 0.5)),
                )
            else:
                weights = case_class_weights(dataset.windows)
            sampler = WeightedRandomSampler(
                weights,
                num_samples=len(dataset),
                replacement=True,
                generator=generator,
            )
            shuffle = False
        loaders[name] = DataLoader(
            dataset,
            shuffle=shuffle,
            sampler=sampler,
            generator=generator,
            **repeated,
        )
        loaders[f"{name}_stats"] = DataLoader(dataset, shuffle=False, **common)
    return loaders
