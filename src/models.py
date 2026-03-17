from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Query:
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Document:
    id: str
    title: str
    content: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RetrievalResult:
    agent_name: str
    search_query: str
    documents: list[Document]


@dataclass(slots=True)
class RAGResponse:
    answer: str
    routes: list[str]
    context: list[Document]
