from __future__ import annotations

from dataclasses import dataclass

from llm import OllamaClient
from models import Query, RetrievalResult


@dataclass(slots=True)
class ContextGenerator:
    llm: OllamaClient

    def generate(self, query: Query, retrievals: list[RetrievalResult]) -> str:
        if not any(retrieval.documents for retrieval in retrievals):
            return f"No results found for: {query.text}"

        lines = [f"User question: {query.text}", "Retrieved context from specialists:"]
        for retrieval in retrievals:
            lines.append(f"Agent route: {retrieval.agent_name}")
            lines.append(f"Retriever search query: {retrieval.search_query}")
            for index, document in enumerate(retrieval.documents, start=1):
                lines.append(f"{index}. {document.title} [{document.source}]")
                lines.append(f"   {document.content}")

        prompt = "\n".join(lines)
        system = (
            "You are a sports RAG answer generator. Synthesize across all provided specialist contexts. "
            "Use only the retrieved context. "
            "If the context is insufficient, say that directly. Be concise and factual."
        )
        return self.llm.generate(prompt=prompt, system=system, temperature=0.2)
