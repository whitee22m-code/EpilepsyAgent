"""Window- and event-level metrics for leakage-aware seizure prediction."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch


def _as_1d(values: Any, dtype: Any) -> np.ndarray:
    array = np.asarray(values, dtype=dtype).reshape(-1)
    return array


def binary_window_metrics(
    labels: Any, probabilities: Any, threshold: float = 0.5
) -> dict[str, float]:
    """Compute dependency-light binary metrics; undefined metrics are NaN."""

    truth = _as_1d(labels, np.int64)
    scores = _as_1d(probabilities, np.float64)
    if truth.shape != scores.shape or truth.size == 0:
        raise ValueError("labels and probabilities must be non-empty arrays of equal length")
    if not np.isin(truth, [0, 1]).all():
        raise ValueError("binary labels must contain only 0 and 1")
    if not np.isfinite(scores).all():
        raise ValueError("probabilities must be finite")
    predicted = scores >= threshold
    positive = truth == 1
    negative = ~positive
    tp = int(np.sum(predicted & positive))
    tn = int(np.sum(~predicted & negative))
    fp = int(np.sum(predicted & negative))
    fn = int(np.sum(~predicted & positive))
    sensitivity = tp / (tp + fn) if tp + fn else math.nan
    specificity = tn / (tn + fp) if tn + fp else math.nan
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if positive.any() and precision + sensitivity else 0.0

    positives = int(positive.sum())
    negatives = int(negative.sum())
    auroc = math.nan
    auprc = math.nan
    if positives and negatives:
        order = np.argsort(-scores, kind="mergesort")
        sorted_scores = scores[order]
        sorted_truth = truth[order]
        distinct_ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), truth.size - 1]
        true_positive = np.cumsum(sorted_truth)[distinct_ends]
        false_positive = 1 + distinct_ends - true_positive
        tpr = np.r_[0.0, true_positive / positives]
        fpr = np.r_[0.0, false_positive / negatives]
        # NumPy 2.4 removed trapz; NumPy 1.26 does not have trapezoid.
        if hasattr(np, "trapezoid"):
            auroc = float(np.trapezoid(tpr, fpr))
        else:
            auroc = float(np.trapz(tpr, fpr))
        recall = true_positive / positives
        precision_curve = true_positive / (true_positive + false_positive)
        auprc = float(np.sum(np.diff(np.r_[0.0, recall]) * precision_curve))
    # Ranking metrics are undefined when either class is absent.  Returning 1.0
    # for an all-positive validation set would make an unusable fold look
    # perfect and corrupt checkpoint selection.

    return {
        "auroc": auroc,
        "auprc": auprc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": f1,
        "accuracy": (tp + tn) / truth.size,
        "precision": precision,
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "threshold": float(threshold),
    }


@dataclass(frozen=True)
class AlarmPolicy:
    """Operational interpretation of a positive prediction.

    A decision emitted at time ``t`` predicts seizures in
    ``[t + SPH, t + SPH + SOP]``. Refractory suppression starts at the alarm
    itself. Warning time counts the SOP interval after the SPH has elapsed.
    """

    threshold: float = 0.5
    sph_seconds: float = 300.0
    sop_seconds: float = 1800.0
    refractory_seconds: float | None = None

    @property
    def effective_refractory_seconds(self) -> float:
        return float(
            self.refractory_seconds
            if self.refractory_seconds is not None
            else self.sph_seconds + self.sop_seconds
        )


def _merge_intervals(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]


def _interval_duration(intervals: Sequence[tuple[float, float]]) -> float:
    return sum(end - start for start, end in _merge_intervals(intervals))


def _intersection_duration(
    first: Sequence[tuple[float, float]], second: Sequence[tuple[float, float]]
) -> float:
    left = _merge_intervals(first)
    right = _merge_intervals(second)
    i = j = 0
    duration = 0.0
    while i < len(left) and j < len(right):
        duration += max(0.0, min(left[i][1], right[j][1]) - max(left[i][0], right[j][0]))
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return duration


def event_metrics_for_timeline(
    decision_times_seconds: Sequence[float],
    probabilities: Sequence[float],
    seizure_onsets_seconds: Sequence[float],
    monitored_intervals: Sequence[tuple[float, float]],
    policy: AlarmPolicy | None = None,
) -> dict[str, Any]:
    """Generate non-duplicated alarms and score them against seizure events."""

    policy = policy or AlarmPolicy()
    if len(decision_times_seconds) != len(probabilities):
        raise ValueError("decision times and probabilities must have equal length")
    ordered = sorted(zip(decision_times_seconds, probabilities), key=lambda item: item[0])
    alarms: list[float] = []
    refractory_until = -math.inf
    for timestamp, probability in ordered:
        if probability >= policy.threshold and timestamp >= refractory_until:
            alarms.append(float(timestamp))
            refractory_until = timestamp + policy.effective_refractory_seconds
    onsets = sorted({float(value) for value in seizure_onsets_seconds if math.isfinite(value)})
    detected = []
    latencies = []
    qualifying_alarms: set[int] = set()
    for onset in onsets:
        candidates = [
            (index, alarm)
            for index, alarm in enumerate(alarms)
            if alarm + policy.sph_seconds <= onset <= alarm + policy.sph_seconds + policy.sop_seconds
        ]
        detected.append(bool(candidates))
        if candidates:
            # The latest qualifying alarm is the operational lead time clinicians receive.
            index, latest_alarm = candidates[-1]
            qualifying_alarms.update(candidate[0] for candidate in candidates)
            latencies.append(onset - latest_alarm)
    false_alarms = len(alarms) - len(qualifying_alarms)
    monitored_seconds = _interval_duration(monitored_intervals)
    warnings = [
        (alarm + policy.sph_seconds, alarm + policy.sph_seconds + policy.sop_seconds)
        for alarm in alarms
    ]
    warning_seconds = _intersection_duration(warnings, monitored_intervals)
    return {
        "event_sensitivity": sum(detected) / len(onsets) if onsets else math.nan,
        "detected_events": int(sum(detected)),
        "total_events": len(onsets),
        "alarm_count": len(alarms),
        "false_alarms": false_alarms,
        "false_alarms_per_hour": false_alarms / (monitored_seconds / 3600.0)
        if monitored_seconds > 0
        else math.nan,
        "time_in_warning": warning_seconds / monitored_seconds
        if monitored_seconds > 0
        else math.nan,
        "mean_warning_latency_seconds": float(np.mean(latencies)) if latencies else math.nan,
        "median_warning_latency_seconds": float(np.median(latencies)) if latencies else math.nan,
        "warning_latencies_seconds": latencies,
        "monitoring_hours": monitored_seconds / 3600.0,
        "alarm_times_seconds": alarms,
        "policy": asdict(policy) | {"effective_refractory_seconds": policy.effective_refractory_seconds},
        "uncertainty": {
            "test_event_count": len(onsets),
            "sparse_test_events": len(onsets) < 3,
            "interpretation": (
                "high_uncertainty_fewer_than_3_test_events"
                if len(onsets) < 3
                else "standard_event_count"
            ),
        },
    }


def _metadata_rows(metadata: Any, batch_size: int) -> list[dict[str, Any]]:
    if metadata is None:
        return [{} for _ in range(batch_size)]
    if isinstance(metadata, Sequence) and not isinstance(metadata, (str, bytes, Mapping)):
        if len(metadata) != batch_size or not all(isinstance(row, Mapping) for row in metadata):
            return [{} for _ in range(batch_size)]
        return [dict(row) for row in metadata]
    if not isinstance(metadata, Mapping):
        return [{} for _ in range(batch_size)]
    rows = [{} for _ in range(batch_size)]
    for key, value in metadata.items():
        if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == batch_size:
            values = value.detach().cpu().tolist()
        elif isinstance(value, np.ndarray) and value.ndim and value.shape[0] == batch_size:
            values = value.tolist()
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) == batch_size:
            values = list(value)
        else:
            values = [value] * batch_size
        for index, item in enumerate(values):
            rows[index][key] = item
    return rows


def _finite_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return None
        value = value.item()
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


class EventMetricAccumulator:
    """Collect CHB-MIT metadata and compute patient-timeline event metrics."""

    def __init__(self, policy: AlarmPolicy | None = None) -> None:
        self.policy = policy or AlarmPolicy()
        self._patients: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"decisions": [], "onsets": set(), "intervals": []}
        )

    def update(self, probabilities: torch.Tensor, metadata: Any) -> None:
        values = probabilities.detach().cpu().reshape(-1).tolist()
        for probability, row in zip(values, _metadata_rows(metadata, len(values))):
            patient = str(row.get("patient_id", row.get("case_id", "unknown")))
            start = _finite_float(row.get("timeline_start_seconds", row.get("start_seconds")))
            end = _finite_float(row.get("timeline_end_seconds", row.get("end_seconds")))
            if start is None or end is None:
                continue
            state = self._patients[patient]
            state["decisions"].append((end, float(probability)))
            state["intervals"].append((start, end))
            onset = _finite_float(row.get("seizure_onset_seconds"))
            if onset is not None:
                state["onsets"].add(onset)

    @property
    def available(self) -> bool:
        return any(state["decisions"] for state in self._patients.values())

    def compute(self) -> dict[str, Any]:
        if not self.available:
            return {"available": False}
        patient_results = {}
        total_events = detected = alarms = false_alarms = 0
        monitoring_hours = warning_hours = 0.0
        latencies: list[float] = []
        patient_sensitivity: list[float] = []
        patient_false_alarm_rate: list[float] = []
        patient_time_in_warning: list[float] = []
        patient_latency: list[float] = []
        for patient, state in self._patients.items():
            decisions = sorted(state["decisions"])
            result = event_metrics_for_timeline(
                [item[0] for item in decisions],
                [item[1] for item in decisions],
                sorted(state["onsets"]),
                state["intervals"],
                self.policy,
            )
            patient_results[patient] = result
            total_events += result["total_events"]
            detected += result["detected_events"]
            alarms += result["alarm_count"]
            false_alarms += result["false_alarms"]
            monitoring_hours += result["monitoring_hours"]
            warning_hours += result["time_in_warning"] * result["monitoring_hours"]
            latencies.extend(result["warning_latencies_seconds"])
            if math.isfinite(result["event_sensitivity"]):
                patient_sensitivity.append(result["event_sensitivity"])
            if math.isfinite(result["false_alarms_per_hour"]):
                patient_false_alarm_rate.append(result["false_alarms_per_hour"])
            if math.isfinite(result["time_in_warning"]):
                patient_time_in_warning.append(result["time_in_warning"])
            if math.isfinite(result["mean_warning_latency_seconds"]):
                patient_latency.append(result["mean_warning_latency_seconds"])
        return {
            "available": True,
            "aggregation": "patient_macro",
            "event_sensitivity": float(np.mean(patient_sensitivity))
            if patient_sensitivity
            else math.nan,
            "detected_events": detected,
            "total_events": total_events,
            "alarm_count": alarms,
            "false_alarms": false_alarms,
            "false_alarms_per_hour": float(np.mean(patient_false_alarm_rate))
            if patient_false_alarm_rate
            else math.nan,
            "time_in_warning": float(np.mean(patient_time_in_warning))
            if patient_time_in_warning
            else math.nan,
            "mean_warning_latency_seconds": float(np.mean(patient_latency))
            if patient_latency
            else math.nan,
            "pooled_event_sensitivity": detected / total_events if total_events else math.nan,
            "pooled_false_alarms_per_hour": false_alarms / monitoring_hours
            if monitoring_hours > 0
            else math.nan,
            "pooled_time_in_warning": warning_hours / monitoring_hours
            if monitoring_hours > 0
            else math.nan,
            "pooled_mean_warning_latency_seconds": float(np.mean(latencies))
            if latencies
            else math.nan,
            "monitoring_hours": monitoring_hours,
            "policy": asdict(self.policy)
            | {"effective_refractory_seconds": self.policy.effective_refractory_seconds},
            "patients": patient_results,
        }
