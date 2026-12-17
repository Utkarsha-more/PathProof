from app.agents.researcher import ResearcherAgent
from app.core.config import Settings, get_settings
from app.providers.tavily import TavilyProvider
from app.research.query_builder import ResearchQueryBuilder


def build_researcher_agent(settings: Settings | None = None) -> ResearcherAgent:
    config = settings or get_settings()
    provider = TavilyProvider(
        api_key=config.tavily_api_key,
        search_depth=config.tavily_search_depth,
        max_results=config.tavily_max_results,
        timeout_seconds=config.tavily_timeout_seconds,
        retry_attempts=config.tavily_retry_attempts,
    )
    return ResearcherAgent(provider, ResearchQueryBuilder(max_queries=config.research_max_queries))
