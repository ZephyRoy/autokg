from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


class LLMClient(Protocol):
    model: str

    def complete(self, prompt: str) -> str:
        raise NotImplementedError


@dataclass
class StaticLLMClient:
    response: str
    model: str = "static-llm"
    prompts: list[str] = field(default_factory=list)

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.response
