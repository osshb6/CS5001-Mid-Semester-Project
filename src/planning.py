from __future__ import annotations

from dataclasses import dataclass

from llm import OllamaClient
from models import Query


@dataclass(slots=True)
class OllamaQueryPlanner:
    llm: OllamaClient
    system_prompt: str

    def plan(self, query: Query) -> str:
        prompt = (
            f"User question: {query.text}\n"
            "Return only the best short search query for this specialist."
        )
        planned = self.llm.generate(prompt=prompt, system=self.system_prompt, temperature=0.0)
        return planned.strip() or query.text
