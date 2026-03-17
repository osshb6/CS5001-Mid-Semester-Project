from __future__ import annotations

import argparse
import os

from dotenv import load_dotenv

from agents import RetrievalAgent
from generator import ContextGenerator
from llm import OllamaClient, ollama_api_key_from_env, ollama_host_from_env
from models import Query
from planning import OllamaQueryPlanner
from retrievers import EspnNewsRetriever, NflverseStatsRetriever
from router import RouterAgent

load_dotenv()

def build_router_agent() -> RouterAgent:
    host = ollama_host_from_env()
    api_key = ollama_api_key_from_env()
    model = os.getenv("OLLAMA_MODEL", "devstral-small-2:24b-cloud")
    router_llm = OllamaClient(model=model, host=host, api_key=api_key)
    stats_llm = OllamaClient(model=model, host=host, api_key=api_key)
    news_llm = OllamaClient(model=model, host=host, api_key=api_key)
    generator_llm = OllamaClient(model=model, host=host, api_key=api_key)
    generator = ContextGenerator(llm=generator_llm)
    stats_agent = RetrievalAgent(
        name="stats",
        planner=OllamaQueryPlanner(
            llm=stats_llm,
            system_prompt=(
                "You prepare short search queries for an nflverse NFL stats retriever. "
                "Return only a concise NFL player or team lookup phrase."
            ),
        ),
        retriever=NflverseStatsRetriever(),
    )
    news_agent = RetrievalAgent(
        name="news",
        planner=OllamaQueryPlanner(
            llm=news_llm,
            system_prompt=(
                "You prepare short search queries for an ESPN sports news retriever. "
                "Return only a concise news topic phrase."
            ),
        ),
        retriever=EspnNewsRetriever(),
    )
    return RouterAgent(llm=router_llm, generator=generator, stats_agent=stats_agent, news_agent=news_agent)


def main() -> None:
    parser = argparse.ArgumentParser(description="Route sports queries to a stats or news retriever.")
    parser.add_argument("query", help="Natural-language question to route.")
    parser.add_argument("--player", help="Optional player search override for nflverse stats.")
    args = parser.parse_args()

    router = build_router_agent()
    query = Query(text=args.query, metadata={"player": args.player} if args.player else {})
    response = router.answer(query)

    print(f"Routes used: {', '.join(response.routes)}")
    print(response.answer)
    if response.context:
        print("\nRetrieved documents:")
        for document in response.context:
            print(f"- {document.title} [{document.source}]")


if __name__ == "__main__":
    main()
