"""Lazy datasets over serialized CHB-MIT window references."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .channels import STANDARD_18_BIPOLAR_CHANNELS
from .edf import EDFWindow
from .loso import load_loso_folds, validate_loso_folds
from .target_adaptive import (
    load_target_adaptive_folds,
    validate_target_adaptive_folds,
)
from .preprocessing import (
    BandpassConfig,
    read_preprocessed_edf_window,
    read_preprocessed_edf_windows,
)
from .windows import WindowReference, load_window_index


def _references(
    value: dict[str, Any] | Sequence[dict[str, Any]] | str | Path,
) -> list[dict[str, Any]]:
    if isinstance(value, (str, Path)):
        value = load_window_index(value)
    if isinstance(value, Mapping):
        value = value.get("windows", [])
    return [dict(item) for item in value]


def patient_window_references(
    index: dict[str, Any] | Sequence[dict[str, Any]] | str | Path,
    patient_id: str,
    split: str | None = None,
) -> list[dict[str, Any]]:
    references = [item for item in _references(index) if item["patient_id"] == patient_id]
    if split is not None:
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Unknown split: {split}")
        references = [item for item in references if item["split"] == split]
    return references


class CHBMITWindowDataset:
    """Load and preprocess only the requested EDF window in ``__getitem__``."""

    def __init__(
        self,
        dataset_root: str | Path,
        windows: dict[str, Any] | Sequence[dict[str, Any]] | str | Path,
        *,
        split: str | None = None,
        patient_id: str | None = None,
        filter_config: BandpassConfig | None = None,
        reader: Callable[..., EDFWindow] | None = None,
        transform: Callable[[Any], Any] | None = None,
    ) -> None:
        self.dataset_root = Path(dataset_root).expanduser().resolve()
        references = _references(windows)
        if split is not None:
            if split not in {"train", "validation", "test"}:
                raise ValueError(f"Unknown split: {split}")
            references = [item for item in references if item["split"] == split]
        if patient_id is not None:
            references = [item for item in references if item["patient_id"] == patient_id]
        self.windows = tuple(WindowReference.from_dict(item) for item in references)
        self.filter_config = filter_config
        self.reader = reader or read_preprocessed_edf_window
        self._record_reader = read_preprocessed_edf_windows if reader is None else None
        self.transform = transform
        self._cache: tuple[EDFWindow, ...] | None = None

    def __len__(self) -> int:
        return len(self.windows)

    @property
    def is_preloaded(self) -> bool:
        return self._cache is not None

    def _read_window(self, index: int) -> EDFWindow:
        reference = self.windows[index]
        source = (self.dataset_root / reference.relative_path).resolve()
        try:
            source.relative_to(self.dataset_root)
        except ValueError as exc:
            raise ValueError(
                f"Window path escapes dataset root: {reference.relative_path}"
            ) from exc
        window = self.reader(
            path=source,
            start_seconds=reference.start_seconds,
            duration_seconds=reference.end_seconds - reference.start_seconds,
            channels=STANDARD_18_BIPOLAR_CHANNELS,
            filter_config=self.filter_config,
        )
        return window

    def _read_record_windows(
        self,
        indices: Sequence[int],
    ) -> tuple[tuple[int, ...], tuple[EDFWindow, ...]]:
        if self._record_reader is None or not indices:
            raise RuntimeError("record-grouped reading is unavailable")
        references = [self.windows[index] for index in indices]
        relative_path = references[0].relative_path
        if any(reference.relative_path != relative_path for reference in references):
            raise ValueError("record group contains multiple EDF paths")
        source = (self.dataset_root / relative_path).resolve()
        try:
            source.relative_to(self.dataset_root)
        except ValueError as exc:
            raise ValueError(f"Window path escapes dataset root: {relative_path}") from exc
        requests = tuple(
            (
                reference.start_seconds,
                reference.end_seconds - reference.start_seconds,
            )
            for reference in references
        )
        windows = self._record_reader(
            path=source,
            requests=requests,
            channels=STANDARD_18_BIPOLAR_CHANNELS,
            filter_config=self.filter_config,
        )
        return tuple(indices), tuple(windows)

    def preload(
        self,
        *,
        max_workers: int = 1,
        progress: Callable[[int, int], None] | None = None,
    ) -> "CHBMITWindowDataset":
        """Read and preprocess every referenced window once, preserving order.

        The cache stores pre-transform windows so an optional runtime transform
        retains its usual per-access semantics. A failed preload is atomic: the
        existing cache is left unchanged rather than exposing partial data.
        """

        if max_workers < 1:
            raise ValueError("max_workers must be positive")
        if self._cache is not None:
            if progress is not None:
                progress(len(self), len(self))
            return self
        total = len(self)
        loaded: list[EDFWindow | None] = [None] * total
        if self._record_reader is not None:
            grouped: dict[str, list[int]] = {}
            for index, reference in enumerate(self.windows):
                grouped.setdefault(reference.relative_path, []).append(index)
            tasks: Sequence[Any] = tuple(grouped.values())
            function: Callable[..., Any] = self._read_record_windows
        else:
            tasks = tuple(range(total))
            function = self._read_window
        if max_workers == 1:
            iterator = map(function, tasks)
            executor = None
        else:
            executor = ThreadPoolExecutor(max_workers=max_workers)
            iterator = executor.map(function, tasks)
        try:
            completed = 0
            for task, result in zip(tasks, iterator):
                if self._record_reader is None:
                    loaded[int(task)] = result
                    completed += 1
                else:
                    indices, windows = result
                    if len(indices) != len(windows):
                        raise RuntimeError("record reader returned the wrong window count")
                    for index, window in zip(indices, windows):
                        loaded[index] = window
                    completed += len(indices)
                if progress is not None:
                    progress(completed, total)
        finally:
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)
        if any(window is None for window in loaded):
            raise RuntimeError("preload did not populate every requested window")
        self._cache = tuple(window for window in loaded if window is not None)
        return self

    def __getitem__(self, index: int) -> dict[str, Any]:
        reference = self.windows[index]
        window = (
            self._cache[index]
            if self._cache is not None
            else self._read_window(index)
        )
        raw = window.data if self.transform is None else self.transform(window.data)
        try:
            import numpy as np

            channel_mask: Any = np.ones(len(STANDARD_18_BIPOLAR_CHANNELS), dtype=np.float32)
        except ImportError:
            channel_mask = tuple(1.0 for _ in STANDARD_18_BIPOLAR_CHANNELS)
        metadata = reference.to_dict()
        metadata["channel_names"] = list(STANDARD_18_BIPOLAR_CHANNELS)
        metadata["reader"] = dict(window.metadata)
        return {
            "raw": raw,
            "label": reference.label,
            "channel_mask": channel_mask,
            "metadata": metadata,
        }


def build_patient_datasets(
    dataset_root: str | Path,
    window_index: dict[str, Any] | str | Path,
    patient_id: str,
    **dataset_kwargs: Any,
) -> dict[str, CHBMITWindowDataset]:
    """Return the three chronological split datasets for a trainable patient."""

    return {
        split: CHBMITWindowDataset(
            dataset_root,
            window_index,
            split=split,
            patient_id=patient_id,
            **dataset_kwargs,
        )
        for split in ("train", "validation", "test")
    }


def build_loso_datasets(
    dataset_root: str | Path,
    window_index: dict[str, Any] | str | Path,
    folds: dict[str, Any] | str | Path,
    fold_index: int,
    test_case_id: str | None = None,
    **dataset_kwargs: Any,
) -> dict[str, CHBMITWindowDataset]:
    """Materialize one recording-case LOSO fold as three lazy datasets."""

    fold_payload = load_loso_folds(folds) if isinstance(folds, (str, Path)) else dict(folds)
    validate_loso_folds(fold_payload)
    fold_index = int(fold_index)
    available_folds = fold_payload["folds"]
    if fold_index < 0 or fold_index >= len(available_folds):
        raise ValueError(f"LOSO fold index out of range: {fold_index}")
    fold = available_folds[fold_index]
    expected_test_case = str(fold["test_case_id"])
    if test_case_id is not None and str(test_case_id) != expected_test_case:
        raise ValueError(
            f"fold {fold_index} test case is {expected_test_case!r}, "
            f"not {test_case_id!r}"
        )

    references = _references(window_index)
    datasets: dict[str, CHBMITWindowDataset] = {}
    for split in ("train", "validation", "test"):
        case_ids = set(fold[f"{split}_cases"])
        materialized = [
            {**reference, "split": split}
            for reference in references
            if reference.get("case_id", reference["patient_id"]) in case_ids
        ]
        if not materialized:
            raise ValueError(f"LOSO fold {fold_index} has no {split} windows")
        labels = {int(reference["label"]) for reference in materialized}
        if split != "test" and labels != {0, 1}:
            raise ValueError(
                f"LOSO fold {fold_index} {split} must contain both binary labels"
            )
        datasets[split] = CHBMITWindowDataset(
            dataset_root,
            materialized,
            **dataset_kwargs,
        )
    return datasets


def build_target_adaptive_datasets(
    dataset_root: str | Path,
    chronological_index: dict[str, Any] | str | Path,
    corpus_index: dict[str, Any] | str | Path,
    folds: dict[str, Any] | str | Path,
    fold_index: int,
    target_case_id: str | None = None,
    **dataset_kwargs: Any,
) -> dict[str, CHBMITWindowDataset]:
    """Materialize the permitted stage datasets for one target-adaptive fold."""

    fold_payload = (
        load_target_adaptive_folds(folds)
        if isinstance(folds, (str, Path))
        else dict(folds)
    )
    validate_target_adaptive_folds(fold_payload)
    fold_index = int(fold_index)
    available_folds = fold_payload["folds"]
    if fold_index < 0 or fold_index >= len(available_folds):
        raise ValueError(f"target-adaptive fold index out of range: {fold_index}")
    fold = available_folds[fold_index]
    target = str(fold["target_case_id"])
    if target_case_id is not None and str(target_case_id) != target:
        raise ValueError(
            f"fold {fold_index} target case is {target!r}, not {target_case_id!r}"
        )

    chronological = _references(chronological_index)
    corpus = _references(corpus_index)
    source_selection = set(fold["source_selection_cases"])
    source_development = set(fold["source_development_cases"])
    source_all = set(fold["source_cases"])

    def source_rows(case_ids: set[str], split: str) -> list[dict[str, Any]]:
        return [
            {**row, "split": split}
            for row in corpus
            if str(row.get("case_id", row["patient_id"])) in case_ids
        ]

    target_rows = [
        row
        for row in chronological
        if str(row.get("case_id", row["patient_id"])) == target
    ]
    tier = str(fold["tier"])
    if tier == "A":
        required = {"train", "validation", "test"}
    elif tier == "B":
        required = {"train", "test"}
    else:
        required = {"train"}
    present = {str(row["split"]) for row in target_rows}
    if not required.issubset(present):
        raise ValueError(
            f"target {target} tier {tier} lacks chronological splits: "
            f"{sorted(required.difference(present))}"
        )

    target_train = [row for row in target_rows if row["split"] == "train"]
    target_validation = [
        row for row in target_rows if row["split"] == "validation"
    ]
    target_test = (
        [{**row, "split": "test"} for row in target_rows]
        if tier == "C"
        else [row for row in target_rows if row["split"] == "test"]
    )
    target_split_ids = {
        name: {str(row["window_id"]) for row in rows}
        for name, rows in {
            "train": target_train if tier != "C" else [],
            "validation": target_validation if tier == "A" else [],
            "test": target_test,
        }.items()
    }
    if any(
        target_split_ids[left] & target_split_ids[right]
        for left, right in (("train", "validation"), ("train", "test"), ("validation", "test"))
    ):
        raise ValueError(f"target {target} has overlapping chronological windows")

    rows_by_name: dict[str, list[dict[str, Any]]] = {
        "source_selection": source_rows(source_selection, "source_selection"),
        "source_development": source_rows(source_development, "source_development"),
        "source_all": source_rows(source_all, "source_all"),
        "test": [{**row, "split": "test"} for row in target_test],
    }
    if tier in {"A", "B"}:
        rows_by_name["adaptation_selection"] = source_rows(
            source_selection, "adaptation_selection"
        ) + [{**row, "split": "adaptation_selection"} for row in target_train]
        rows_by_name["adaptation_refit"] = source_rows(
            source_all, "adaptation_refit"
        ) + [{**row, "split": "adaptation_refit"} for row in target_train]
    if tier == "A":
        rows_by_name["target_validation"] = [
            {**row, "split": "target_validation"} for row in target_validation
        ]

    for name, rows in rows_by_name.items():
        if not rows:
            raise ValueError(f"target-adaptive fold {fold_index} has no {name} windows")
    test_ids = {str(row["window_id"]) for row in rows_by_name["test"]}
    for name, rows in rows_by_name.items():
        if name != "test" and test_ids & {str(row["window_id"]) for row in rows}:
            raise ValueError(f"target test windows leaked into {name}")

    return {
        name: CHBMITWindowDataset(dataset_root, rows, **dataset_kwargs)
        for name, rows in rows_by_name.items()
    }
