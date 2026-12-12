"""Typed, serializable execution traces for agent runs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, ClassVar
from uuid import uuid4


class TraceEventKind(StrEnum):
    RUN_STARTED = "run_started"
    STATE_UPDATED = "state_updated"
    MODEL_REQUEST = "model_request"
    MODEL_RESPONSE = "model_response"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    TOOL_EVIDENCE = "tool_evidence"
    RUN_FINISHED = "run_finished"


@dataclass(frozen=True)
class TraceEvent:
    sequence: int
    kind: TraceEventKind
    timestamp: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolEvidenceRecord:
    """Structured evidence extracted from a tool result."""

    evidence_id: str
    tool: str
    success: bool
    has_output: bool
    evidence_type: str
    source: str | None = None
    root: str | None = None
    pattern: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    content: str | None = None
    files: list[str] = field(default_factory=list)
    directories: list[str] = field(default_factory=list)
    truncated: bool | None = None
    matches: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None

    @classmethod
    def from_tool_result(cls, evidence_id: str, tool: str, result: str) -> "ToolEvidenceRecord | None":
        try:
            payload: Any = json.loads(result)
        except (TypeError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict) or "error" in payload:
            return None

        if tool == "list_files":
            files = payload.get("files", [])
            directories = payload.get("directories", [])
            if not isinstance(files, list):
                files = []
            if not isinstance(directories, list):
                directories = []
            return cls(
                evidence_id=evidence_id,
                tool=tool,
                success=True,
                has_output=bool(files or directories),
                evidence_type="workspace_inventory",
                root=payload.get("root") if isinstance(payload.get("root"), str) else None,
                pattern=payload.get("pattern") if isinstance(payload.get("pattern"), str) else None,
                files=[item for item in files if isinstance(item, str)],
                directories=[item for item in directories if isinstance(item, str)],
                truncated=payload.get("truncated") if isinstance(payload.get("truncated"), bool) else None,
            )

        if tool == "read_file":
            content = payload.get("content")
            if not isinstance(content, str) or not content.strip():
                return None
            start_line = payload.get("start_line", 1)
            end_line = payload.get("end_line", payload.get("total_lines", len(content.splitlines())))
            return cls(
                evidence_id=evidence_id,
                tool=tool,
                success=True,
                has_output=True,
                evidence_type="source_text",
                source=payload.get("path") if isinstance(payload.get("path"), str) else None,
                start_line=start_line if isinstance(start_line, int) else None,
                end_line=end_line if isinstance(end_line, int) else None,
                content=content,
            )

        if tool == "search_files":
            raw_matches = payload.get("matches", [])
            matches = [
                {key: item.get(key) for key in ("path", "line", "text")}
                for item in raw_matches if isinstance(item, dict)
            ] if isinstance(raw_matches, list) else []
            if not matches:
                return None
            return cls(
                evidence_id=evidence_id,
                tool=tool,
                success=True,
                has_output=True,
                evidence_type="search_matches",
                matches=matches,
            )
        return None


@dataclass
class RunTrace:
    """One run's ordered execution events, suitable for inspection or evaluation."""

    model_name: str
    run_id: str = field(default_factory=lambda: uuid4().hex)
    started_at: str = field(default_factory=lambda: _utc_now())
    finished_at: str | None = None
    events: list[TraceEvent] = field(default_factory=list)

    _SENSITIVE_ARGUMENTS: ClassVar[set[str]] = {
        "content", "old_text", "new_text", "api_key", "token", "authorization",
    }

    def emit(self, kind: TraceEventKind, **data: Any) -> TraceEvent:
        event = TraceEvent(
            sequence=len(self.events) + 1,
            kind=kind,
            timestamp=_utc_now(),
            data=data,
        )
        self.events.append(event)
        return event

    def start(self, *, prompt_chars: int) -> TraceEvent:
        return self.emit(TraceEventKind.RUN_STARTED, prompt_chars=prompt_chars)

    def state_updated(self, *, objective_chars: int, subtask_chars: int, constraint_count: int) -> TraceEvent:
        return self.emit(
            TraceEventKind.STATE_UPDATED,
            objective_chars=objective_chars,
            subtask_chars=subtask_chars,
            constraint_count=constraint_count,
        )

    def model_request(self, *, stage: str, message_count: int, context_chars: int, **metadata: Any) -> TraceEvent:
        return self.emit(
            TraceEventKind.MODEL_REQUEST,
            stage=stage,
            message_count=message_count,
            context_chars=context_chars,
            **metadata,
        )

    def model_response(self, *, stage: str, **data: Any) -> TraceEvent:
        return self.emit(TraceEventKind.MODEL_RESPONSE, stage=stage, **data)

    def record_tool_evidence(self, record: ToolEvidenceRecord) -> TraceEvent:
        """Append an extracted evidence record to this run's ordered event stream."""
        return self.emit(TraceEventKind.TOOL_EVIDENCE, **asdict(record))

    def record_workspace_inventory(self, inventory: dict[str, Any]) -> ToolEvidenceRecord:
        """Record the automatic path inventory supplied to the model as locator evidence."""
        next_id = sum(event.kind == TraceEventKind.TOOL_EVIDENCE for event in self.events) + 1
        files = inventory.get("files", [])
        directories = inventory.get("directories", [])
        record = ToolEvidenceRecord(
            evidence_id=f"E{next_id}",
            tool="workspace_inventory",
            success=True,
            has_output=bool(files or directories),
            evidence_type="workspace_inventory",
            root=inventory.get("root") if isinstance(inventory.get("root"), str) else None,
            pattern=inventory.get("pattern") if isinstance(inventory.get("pattern"), str) else None,
            files=[item for item in files if isinstance(item, str)] if isinstance(files, list) else [],
            directories=[item for item in directories if isinstance(item, str)] if isinstance(directories, list) else [],
            truncated=inventory.get("truncated") if isinstance(inventory.get("truncated"), bool) else None,
        )
        self.record_tool_evidence(record)
        return record

    @classmethod
    def _safe_arguments(cls, key: str, value: Any) -> Any:
        if key.casefold() in cls._SENSITIVE_ARGUMENTS:
            return {"redacted": True, "chars": len(value) if isinstance(value, str) else None}
        if isinstance(value, dict):
            return {str(child_key): cls._safe_arguments(str(child_key), child_value)
                    for child_key, child_value in value.items()}
        if isinstance(value, list):
            return [cls._safe_arguments("", item) for item in value]
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        return str(value)

    def record_tool_call(self, tool: str, arguments: Any) -> TraceEvent:
        """Record dispatched arguments after redacting sensitive values."""
        return self.emit(
            TraceEventKind.TOOL_CALL,
            tool=tool,
            arguments=self._safe_arguments("arguments", arguments),
        )

    def record_tool_result(self, tool: str, result: str) -> ToolEvidenceRecord | None:
        """Record a tool result and extract recognized workspace evidence."""
        try:
            payload: Any = json.loads(result)
        except (TypeError, json.JSONDecodeError):
            payload = None
        success = isinstance(payload, dict) and "error" not in payload
        self.emit(
            TraceEventKind.TOOL_RESULT,
            tool=tool,
            success=success,
            result_chars=len(result),
        )
        next_id = sum(event.kind == TraceEventKind.TOOL_EVIDENCE for event in self.events) + 1
        record = ToolEvidenceRecord.from_tool_result(f"E{next_id}", tool, result)
        if record is not None:
            self.record_tool_evidence(record)
        return record

    @property
    def tool_evidence(self) -> list[ToolEvidenceRecord]:
        """Return typed evidence records stored in this run's events."""
        return [
            ToolEvidenceRecord(**event.data)
            for event in self.events
            if event.kind == TraceEventKind.TOOL_EVIDENCE
        ]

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
