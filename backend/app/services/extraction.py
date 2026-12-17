from app.agents.extractor import ExtractorAgent
from app.core.config import Settings
from app.services.providers import build_structured_provider


def build_extractor_agent(settings: Settings | None = None) -> ExtractorAgent:
    return ExtractorAgent(build_structured_provider(settings))
