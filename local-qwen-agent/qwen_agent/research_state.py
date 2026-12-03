"""Small evidence ledger kept separate from task state and chat history."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ResearchState:
    question: str = ""
    candidate_sources: list[dict[str, str]] = field(default_factory=list)
    candidate_snippets: list[dict[str, str]] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    sufficient: bool = False


class ResearchStateManager:
    """Record search candidates without presenting them as verified evidence."""

    def __init__(self) -> None:
        self.state = ResearchState()

    def reset(self) -> None:
        self.state = ResearchState()

    def record_search(self, question: str, result: str) -> None:
        if question != self.state.question:
            self.state.candidate_sources.clear()
            self.state.candidate_snippets.clear()
        self.state.question = question
        try:
            payload: Any = json.loads(result)
        except (TypeError, json.JSONDecodeError):
            payload = {}
        results = payload.get("results", []) if isinstance(payload, dict) else []
        for item in results:
            if not isinstance(item, dict) or not item.get("url"):
                continue
            source = {key: str(item.get(key) or "") for key in ("title", "url")}
            if source not in self.state.candidate_sources:
                self.state.candidate_sources.append(source)
            snippet = str(item.get("snippet") or "").strip()
            candidate = {"text": snippet, "source": source["url"]}
            if snippet and candidate not in self.state.candidate_snippets:
                self.state.candidate_snippets.append(candidate)
        self.state.sufficient = False
        self.state.gaps = ["Search results are candidates; source content has not been fetched and evaluated."]

    def state_message(self) -> dict[str, str]:
        return {
            "role": "system",
            "content": "Research Evidence State (candidate search results; not yet verified; separate from task state and history):\n"
            + json.dumps(asdict(self.state), ensure_ascii=False),
        }
