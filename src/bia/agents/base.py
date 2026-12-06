"""Common result shape for every sub-agent, so they can run alone or be chained."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentResult:
    agent: str
    answer: str                                   # human-readable summary
    data: dict[str, Any] = field(default_factory=dict)   # structured output the next agent consumes
    tools_called: list[str] = field(default_factory=list)
    backend: str = "offline"

    def to_dict(self) -> dict:
        return {"agent": self.agent, "answer": self.answer, "data": self.data,
                "tools_called": self.tools_called, "backend": self.backend}


class ToolTracker:
    """Calls LangChain tools and records which ones ran (offline planner)."""

    def __init__(self):
        self.called: list[str] = []

    def __call__(self, tool, **kwargs):
        self.called.append(tool.name)
        return tool.invoke(kwargs)
