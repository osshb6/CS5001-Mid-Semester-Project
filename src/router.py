from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import re
from dataclasses import dataclass

from agents import Generator, RetrievalAgent
from llm import OllamaClient
from models import Document, Query, RAGResponse, RetrievalResult


STAT_TERMS = {
    "attempts",
    "completion",
    "completions",
    "interception",
    "interceptions",
    "passing",
    "receiving",
    "reception",
    "receptions",
    "rushing",
    "sack",
    "sacks",
    "stat",
    "stats",
    "target",
    "targets",
    "touchdown",
    "touchdowns",
    "yards",
}

NEWS_TERMS = {
    "article",
    "articles",
    "breaking",
    "headline",
    "headlines",
    "injury",
    "injuries",
    "news",
    "report",
    "reports",
    "rumor",
    "rumors",
    "update",
    "updates",
}


@dataclass(slots=True)
class RouterAgent:
    llm: OllamaClient
    generator: Generator
    stats_agent: RetrievalAgent
    news_agent: RetrievalAgent

    def answer(self, query: Query) -> RAGResponse:
        selected_agents = self._select_agents(query)
        retrievals = self._gather_retrievals(selected_agents, query)
        answer = self.generator.generate(query, retrievals)
        context: list[Document] = []
        for retrieval in retrievals:
            context.extend(retrieval.documents)
        return RAGResponse(
            answer=answer,
            routes=[agent.name for agent in selected_agents],
            context=context,
        )

    def _select_agents(self, query: Query) -> list[RetrievalAgent]:
        heuristic_routes = self._heuristic_routes(query.text)
        if heuristic_routes is not None:
            return self._agents_for_routes(heuristic_routes)

        system = (
            "You are a router for sports data agents. "
            "Choose one or more routes. "
            "Return JSON only with shape {\"routes\": [\"stats\", \"news\"]}. "
            "Use stats for structured player, team, roster, standings, scores, or season queries. "
            "Use news for headlines, injuries, rumors, reports, breaking updates, or article-style queries. "
            "If the question would benefit from both structured data and current reporting, return both."
        )
        raw = self.llm.generate(prompt=f"User question: {query.text}", system=system, temperature=0.0)
        try:
            routes = json.loads(raw).get("routes", ["news"])
        except json.JSONDecodeError:
            routes = ["news"]

        return self._agents_for_routes(routes)

    def _gather_retrievals(self, selected_agents: list[RetrievalAgent], query: Query) -> list[RetrievalResult]:
        with ThreadPoolExecutor(max_workers=len(selected_agents)) as pool:
            futures = [pool.submit(agent.retrieve_for_query, query) for agent in selected_agents]
            return [future.result() for future in futures]

    def _heuristic_routes(self, text: str) -> list[str] | None:
        lowered = text.lower()
        tokens = set(re.findall(r"[a-z0-9]+", lowered))
        has_year = any(token.isdigit() and len(token) == 4 for token in tokens)
        has_stats = bool(tokens & STAT_TERMS)
        has_news = bool(tokens & NEWS_TERMS)
        starts_with_how_many = lowered.startswith("how many") or " how many " in lowered

        if (has_year and has_stats) or starts_with_how_many:
            if has_news:
                return ["stats", "news"]
            return ["stats"]
        if has_stats and not has_news:
            return ["stats"]
        if has_news and not has_stats:
            return ["news"]
        return None

    def _agents_for_routes(self, routes: list[str]) -> list[RetrievalAgent]:
        selected_agents: list[RetrievalAgent] = []
        for route in routes:
            if route == "stats" and self.stats_agent not in selected_agents:
                selected_agents.append(self.stats_agent)
            elif route == "news" and self.news_agent not in selected_agents:
                selected_agents.append(self.news_agent)
        return selected_agents or [self.news_agent]
