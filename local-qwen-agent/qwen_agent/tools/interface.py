"""Shared interface implemented by native tool registries and future MCP adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class ToolDefinition:
    """Provider-neutral description and JSON input schema for one tool."""

    name: str
    description: str
    parameters: dict[str, Any]


@runtime_checkable
class ToolInterface(Protocol):
    """Model-independent catalogue and asynchronous execution interface."""

    @property
    def tools(self) -> tuple[str, ...]: ...

    def list_tools(self) -> list[ToolDefinition]: ...

    async def dispatch(self, name: str, arguments: Any) -> str: ...
