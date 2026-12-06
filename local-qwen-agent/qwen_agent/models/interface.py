"""Provider-neutral asynchronous model interface used by the agent runtime."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Protocol, runtime_checkable

from ..tools.interface import ToolDefinition


class ModelError(RuntimeError):
    """Provider-neutral error raised when a model request cannot be completed."""


@runtime_checkable
class ModelClient(Protocol):
    """Minimum model API required for planning, streaming, and structured calls.

    Implementations should translate provider errors into `ModelError`.
    """

    @property
    def model_name(self) -> str: ...

    async def chat(
        self,
        messages: list[Any],
        tools: list[ToolDefinition] | None = None,
        *,
        think: bool = True,
        format: str | dict[str, Any] | None = None,
    ) -> Any: ...

    def stream_chat(
        self,
        messages: list[Any],
        tools: list[ToolDefinition] | None = None,
        *,
        think: bool = True,
    ) -> AsyncIterator[Any]: ...
