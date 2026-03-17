from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from models import Query, RetrievalResult


class Retriever(Protocol):
    def retrieve(self, query: Query) -> RetrievalResult:
        ...


class Generator(Protocol):
    def generate(self, query: Query, retrievals: list[RetrievalResult]) -> str:
        ...


class QueryPlanner(Protocol):
    def plan(self, query: Query) -> str:
        ...


@dataclass(slots=True)
class RetrievalAgent:
    name: str
    planner: QueryPlanner
    retriever: Retriever

    def retrieve_for_query(self, query: Query) -> RetrievalResult:
        retrieval_query = self.planner.plan(query)
        return self.retriever.retrieve(
            Query(text=retrieval_query, metadata={**query.metadata, "original_query": query.text})
        )
