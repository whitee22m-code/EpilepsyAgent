"""Per-session EEG state.

The original projects used module globals to expose the active EEG record to
tools.  This module deliberately keeps all mutable state on an explicit context
object so two concurrent sessions cannot see one another's records or evidence.
"""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any, Callable, Mapping
from uuid import uuid4


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _json_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_scalar(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_scalar(item) for item in value]
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except (TypeError, ValueError):
            pass
    return str(value)


@dataclass(frozen=True)
class EEGRecord:
    """Serializable reference to one EEG recording."""

    record_id: str
    source_path: str
    source_type: str = "edf"
    sampling_rate_hz: float | None = None
    channel_names: tuple[str, ...] = ()
    duration_seconds: float | None = None
    n_samples: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_metadata(
        cls,
        source_path: str | Path,
        *,
        sampling_rate_hz: float | None = None,
        channel_names: list[str] | tuple[str, ...] | None = None,
        duration_seconds: float | None = None,
        n_samples: int | None = None,
        metadata: Mapping[str, Any] | None = None,
        source_type: str = "edf",
        record_id: str | None = None,
    ) -> "EEGRecord":
        path = Path(source_path).expanduser().resolve()
        if record_id is None:
            stat_token = "missing"
            if path.exists():
                stat = path.stat()
                stat_token = f"{stat.st_size}:{stat.st_mtime_ns}"
            digest = hashlib.sha256(f"{path}:{stat_token}".encode("utf-8")).hexdigest()[:16]
            record_id = f"{source_type}:{digest}"
        return cls(
            record_id=record_id,
            source_path=str(path),
            source_type=source_type,
            sampling_rate_hz=(
                float(sampling_rate_hz) if sampling_rate_hz is not None else None
            ),
            channel_names=tuple(str(name) for name in (channel_names or ())),
            duration_seconds=(
                float(duration_seconds) if duration_seconds is not None else None
            ),
            n_samples=int(n_samples) if n_samples is not None else None,
            metadata=copy.deepcopy(dict(metadata or {})),
        )

    def public_metadata(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "source_path": self.source_path,
            "source_type": self.source_type,
            "sampling_rate_hz": self.sampling_rate_hz,
            "channel_names": list(self.channel_names),
            "n_channels": len(self.channel_names),
            "duration_seconds": self.duration_seconds,
            "n_samples": self.n_samples,
            "metadata": _json_scalar(self.metadata),
        }


MetadataReader = Callable[[Path], Mapping[str, Any]]


def read_edf_metadata(path: Path) -> dict[str, Any]:
    """Read EDF headers only; signal samples remain unloaded."""

    try:
        from epilepsy.data.edf import read_edf_header

        header = read_edf_header(path)
        rates = header.sampling_rates_hz
        unique_rates = {round(float(rate), 9) for rate in rates}
        sampling_rate_hz = float(rates[0]) if len(unique_rates) == 1 and rates else None
        n_samples = (
            int(round(header.duration_seconds * sampling_rate_hz))
            if sampling_rate_hz is not None
            else None
        )
        return {
            "sampling_rate_hz": sampling_rate_hz,
            "channel_names": list(header.labels),
            "n_samples": n_samples,
            "duration_seconds": header.duration_seconds,
            "metadata": {
                "format": "EDF",
                "patient_id": header.patient_id,
                "recording_id": header.recording_id,
                "start_date": header.start_date,
                "start_time": header.start_time,
                "signal_sampling_rates_hz": list(rates),
                "file_size_bytes": path.stat().st_size,
            },
        }
    except (ImportError, AttributeError):  # pragma: no cover - transitional install fallback
        try:
            import mne
        except ImportError as exc:
            raise RuntimeError("An EDF header reader is required to inspect metadata") from exc
        raw = mne.io.read_raw_edf(str(path), preload=False, verbose="ERROR")
        try:
            sampling_rate_hz = float(raw.info["sfreq"])
            n_samples = int(raw.n_times)
            return {
                "sampling_rate_hz": sampling_rate_hz,
                "channel_names": list(raw.ch_names),
                "n_samples": n_samples,
                "duration_seconds": n_samples / sampling_rate_hz,
                "metadata": {"format": "EDF", "file_size_bytes": path.stat().st_size},
            }
        finally:
            close = getattr(raw, "close", None)
            if callable(close):
                close()


@dataclass
class EEGSessionContext:
    """Owns every mutable object used by a single agent session."""

    config: Mapping[str, Any] = field(default_factory=dict)
    session_id: str = field(default_factory=lambda: uuid4().hex)
    created_at: str = field(default_factory=utc_now)
    record: EEGRecord | None = None
    predictor: Any = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    interactions: list[dict[str, Any]] = field(default_factory=list)
    evidence_records: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    _evidence_sequence: int = field(default=0, init=False, repr=False)
    _lock: RLock = field(default_factory=RLock, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.config = copy.deepcopy(dict(self.config or {}))

    def register_edf(
        self,
        edf_path: str | Path,
        *,
        metadata_reader: MetadataReader | None = None,
    ) -> EEGRecord:
        path = Path(edf_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"EDF file does not exist: {path}")
        reader = metadata_reader or read_edf_metadata
        payload = dict(reader(path))
        record = EEGRecord.from_metadata(
            path,
            sampling_rate_hz=payload.pop("sampling_rate_hz", None),
            channel_names=payload.pop("channel_names", ()),
            duration_seconds=payload.pop("duration_seconds", None),
            n_samples=payload.pop("n_samples", None),
            metadata=payload.pop("metadata", payload),
            source_type="edf",
        )
        return self.register_record(record)

    def register_record(self, record: EEGRecord) -> EEGRecord:
        with self._lock:
            self.record = record
            self.events.append(
                {
                    "timestamp": utc_now(),
                    "event": "record_registered",
                    "record": record.public_metadata(),
                }
            )
        return record

    def set_predictor(self, predictor: Any) -> None:
        with self._lock:
            self.predictor = predictor
            self.events.append(
                {
                    "timestamp": utc_now(),
                    "event": "predictor_configured",
                    "predictor": type(predictor).__name__ if predictor is not None else None,
                }
            )

    def next_evidence_id(self, tool_name: str) -> str:
        safe_name = "".join(character for character in tool_name.upper() if character.isalnum())
        with self._lock:
            self._evidence_sequence += 1
            return f"E_{safe_name}_{self._evidence_sequence:04d}"

    def add_evidence(self, evidence: Mapping[str, Any]) -> None:
        with self._lock:
            self.evidence_records.append(copy.deepcopy(dict(evidence)))

    def add_message(self, role: str, content: Any, **extra: Any) -> None:
        message = {"role": role, "content": _json_scalar(content), **_json_scalar(extra)}
        with self._lock:
            self.messages.append(message)

    def add_interaction(self, interaction: Mapping[str, Any]) -> None:
        with self._lock:
            self.interactions.append(copy.deepcopy(dict(interaction)))

    def add_event(self, event: str, **payload: Any) -> None:
        with self._lock:
            self.events.append(
                {"timestamp": utc_now(), "event": event, **_json_scalar(payload)}
            )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "session_id": self.session_id,
                "created_at": self.created_at,
                "record": self.record.public_metadata() if self.record else None,
                "messages": copy.deepcopy(self.messages),
                "interactions": copy.deepcopy(self.interactions),
                "evidence": copy.deepcopy(self.evidence_records),
                "events": copy.deepcopy(self.events),
            }
