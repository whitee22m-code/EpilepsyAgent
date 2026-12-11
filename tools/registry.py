"""Function registry with explicit session-context injection."""

from __future__ import annotations

import copy
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from agent.context import EEGSessionContext
from agent.evidence import build_tool_evidence


ToolHandler = Callable[..., Mapping[str, Any]]


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    parameters: Mapping[str, Any]
    handler: ToolHandler
    profile: str = "epilepsy"

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": copy.deepcopy(dict(self.parameters)),
            },
        }


class FunctionRegistry:
    """A registry instance contains definitions, never patient/session data."""

    def __init__(self) -> None:
        self._tools: OrderedDict[str, ToolDefinition] = OrderedDict()

    def add(self, definition: ToolDefinition) -> ToolDefinition:
        if definition.name in self._tools:
            raise ValueError(f"Tool already registered: {definition.name}")
        self._tools[definition.name] = definition
        return definition

    def register(
        self,
        *,
        name: str,
        description: str,
        parameters: Mapping[str, Any] | None = None,
        profile: str = "epilepsy",
    ) -> Callable[[ToolHandler], ToolHandler]:
        schema = parameters or {"type": "object", "properties": {}, "additionalProperties": False}

        def decorator(handler: ToolHandler) -> ToolHandler:
            self.add(
                ToolDefinition(
                    name=name,
                    description=description,
                    parameters=schema,
                    handler=handler,
                    profile=profile,
                )
            )
            return handler

        return decorator

    def names(self, profile: str | None = None) -> list[str]:
        return [
            name
            for name, definition in self._tools.items()
            if profile is None or definition.profile == profile
        ]

    def get(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    # Familiar read-only aliases retained for callers migrating from EEGAgent.
    def get_function(self, name: str) -> ToolHandler | None:
        definition = self.get(name)
        return definition.handler if definition else None

    def get_metadata(self, name: str) -> dict[str, Any] | None:
        definition = self.get(name)
        if definition is None:
            return None
        return {
            "name": definition.name,
            "description": definition.description,
            "parameters": copy.deepcopy(dict(definition.parameters)),
            "profile": definition.profile,
        }

    def list_functions(self) -> list[str]:
        return self.names(profile=None)

    def export_openai_tools(self, profile: str | None = "epilepsy") -> list[dict[str, Any]]:
        return [
            definition.openai_schema()
            for definition in self._tools.values()
            if profile is None or definition.profile == profile
        ]

    def export_tool_schemas(self, profile: str | None = "epilepsy") -> list[dict[str, Any]]:
        return self.export_openai_tools(profile=profile)

    def execute(
        self,
        name: str,
        context: EEGSessionContext,
        arguments: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        definition = self.get(name)
        if definition is None:
            raise KeyError(f"Unknown tool: {name}")
        arguments = dict(arguments or {})
        self._validate_arguments(definition, arguments)
        result = dict(definition.handler(context=context, **arguments))
        result.setdefault("tool", name)
        result.setdefault("non_diagnostic", True)
        evidence = build_tool_evidence(context, name, arguments, result).to_dict()
        context.add_evidence(evidence)
        result["evidence_id"] = evidence["id"]
        context.add_event(
            "tool_executed",
            tool=name,
            arguments=arguments,
            status=result.get("status"),
            evidence_id=evidence["id"],
        )
        return result

    @staticmethod
    def _validate_arguments(definition: ToolDefinition, arguments: Mapping[str, Any]) -> None:
        schema = definition.parameters
        properties = dict(schema.get("properties") or {})
        required = set(schema.get("required") or ())
        missing = sorted(required.difference(arguments))
        if missing:
            raise ValueError(
                f"Missing required arguments for {definition.name}: {', '.join(missing)}"
            )
        if schema.get("additionalProperties") is False:
            unexpected = sorted(set(arguments).difference(properties))
            if unexpected:
                raise ValueError(
                    f"Unexpected arguments for {definition.name}: {', '.join(unexpected)}"
                )
        for argument_name, value in arguments.items():
            property_schema = properties.get(argument_name) or {}
            if value is None:
                continue
            expected_type = property_schema.get("type")
            expected_python = {
                "number": (int, float),
                "integer": (int,),
                "string": (str,),
                "boolean": (bool,),
                "object": (Mapping,),
                "array": (list, tuple),
            }.get(expected_type)
            if expected_python is not None and (
                not isinstance(value, expected_python)
                or expected_type in {"number", "integer"}
                and isinstance(value, bool)
            ):
                raise ValueError(
                    f"{argument_name} must have JSON type {expected_type}"
                )
            allowed = property_schema.get("enum")
            if allowed is not None and value not in allowed:
                raise ValueError(f"{argument_name} must be one of {allowed}")
            minimum = property_schema.get("minimum")
            maximum = property_schema.get("maximum")
            if minimum is not None and value < minimum:
                raise ValueError(f"{argument_name} must be >= {minimum}")
            if maximum is not None and value > maximum:
                raise ValueError(f"{argument_name} must be <= {maximum}")
