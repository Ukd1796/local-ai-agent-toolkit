"""Typed, serializable execution traces for agent runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any
from uuid import uuid4


class TraceEventKind(StrEnum):
    RUN_STARTED = "run_started"
    STATE_UPDATED = "state_updated"
    MODEL_REQUEST = "model_request"
    MODEL_RESPONSE = "model_response"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    CLAIM_EVALUATION = "claim_evaluation"
    RUN_FINISHED = "run_finished"


@dataclass(frozen=True)
class TraceEvent:
    sequence: int
    kind: TraceEventKind
    timestamp: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunTrace:
    """One run's ordered execution events, suitable for inspection or evaluation."""

    model_name: str
    run_id: str = field(default_factory=lambda: uuid4().hex)
    started_at: str = field(default_factory=lambda: _utc_now())
    finished_at: str | None = None
    events: list[TraceEvent] = field(default_factory=list)

    def emit(self, kind: TraceEventKind, **data: Any) -> TraceEvent:
        event = TraceEvent(
            sequence=len(self.events) + 1,
            kind=kind,
            timestamp=_utc_now(),
            data=data,
        )
        self.events.append(event)
        return event

    def finish(self, *, status: str, answer_chars: int) -> None:
        if self.finished_at is not None:
            return
        self.finished_at = _utc_now()
        self.emit(TraceEventKind.RUN_FINISHED, status=status, answer_chars=answer_chars)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly snapshot for evaluation artifacts."""
        result = asdict(self)
        result["events"] = [
            {**asdict(event), "kind": event.kind.value}
            for event in self.events
        ]
        return result


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")
