"""Small search-candidate ledger scoped to the active task objective."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ResearchState:
    objective: str = ""
    candidate_sources: list[dict[str, str]] = field(default_factory=list)
    candidate_snippets: list[dict[str, str]] = field(default_factory=list)


class ResearchStateManager:
    """Keep unverified search candidates with their task until its objective changes."""

    def __init__(self) -> None:
        self.state = ResearchState()

    def reset(self) -> None:
        self.state = ResearchState()

    def set_objective(self, objective: str) -> None:
        """Keep candidate search results scoped to the active task objective."""
        if objective != self.state.objective:
            self.state = ResearchState(objective=objective)

    def record_search(self, query: str, result: str) -> None:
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
            candidate = {"text": snippet, "source": source["url"], "query": query}
            if snippet and candidate not in self.state.candidate_snippets:
                self.state.candidate_snippets.append(candidate)
    def state_message(self) -> dict[str, str]:
        return {
            "role": "system",
            "content": "Research Evidence State (active task candidates; unverified; separate from conversation history):\n"
            + json.dumps(asdict(self.state), ensure_ascii=False),
        }
