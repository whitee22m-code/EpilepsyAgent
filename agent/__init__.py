"""Session-scoped agent runtime for EpilepsyAgent."""

from .context import EEGRecord, EEGSessionContext

__all__ = ["EEGRecord", "EEGSessionContext", "EpilepsyReActAgent", "TurnResult"]


def __getattr__(name):
    if name in {"EpilepsyReActAgent", "TurnResult"}:
        from .react import EpilepsyReActAgent, TurnResult

        return {"EpilepsyReActAgent": EpilepsyReActAgent, "TurnResult": TurnResult}[name]
    raise AttributeError(name)
