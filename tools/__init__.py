"""Explicit epilepsy tool profile; importing this package registers nothing globally."""

from .registry import FunctionRegistry, ToolDefinition

__all__ = [
    "EPILEPSY_TOOL_NAMES",
    "FunctionRegistry",
    "ToolDefinition",
    "build_epilepsy_registry",
]


def __getattr__(name):
    if name in {"EPILEPSY_TOOL_NAMES", "build_epilepsy_registry"}:
        from .profile import EPILEPSY_TOOL_NAMES, build_epilepsy_registry

        return {
            "EPILEPSY_TOOL_NAMES": EPILEPSY_TOOL_NAMES,
            "build_epilepsy_registry": build_epilepsy_registry,
        }[name]
    raise AttributeError(name)
