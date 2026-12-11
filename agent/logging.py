"""JSON persistence for an EEGSessionContext."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .context import EEGSessionContext


SENSITIVE_FRAGMENTS = ("api_key", "token", "secret", "password", "authorization")


def redact_sensitive(value: Any) -> Any:
    if isinstance(value, Mapping):
        output = {}
        for key, item in value.items():
            key_text = str(key)
            if any(fragment in key_text.lower() for fragment in SENSITIVE_FRAGMENTS):
                output[key_text] = "<redacted>"
            else:
                output[key_text] = redact_sensitive(item)
        return output
    if isinstance(value, (list, tuple)):
        return [redact_sensitive(item) for item in value]
    return value


class SessionJSONLogger:
    """Writes complete JSON documents using atomic file replacement."""

    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)

    @staticmethod
    def _write(path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
        temporary.replace(path)

    def save(self, context: EEGSessionContext) -> Path:
        session_dir = self.output_dir / context.session_id
        snapshot = context.snapshot()
        self._write(
            session_dir / "session.json",
            {
                "session_id": context.session_id,
                "created_at": context.created_at,
                "record": snapshot["record"],
                "config": redact_sensitive(context.config),
            },
        )
        self._write(session_dir / "interactions.json", snapshot["interactions"])
        self._write(session_dir / "messages.json", snapshot["messages"])
        self._write(session_dir / "evidence.json", snapshot["evidence"])
        self._write(session_dir / "events.json", snapshot["events"])
        return session_dir
