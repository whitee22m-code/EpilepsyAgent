"""Runtime adapters that isolate checkpoint and online-inference contracts."""

from .predictor import CheckpointPredictor

__all__ = ["CheckpointPredictor"]
