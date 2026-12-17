from app.core.config import Settings, get_settings
from app.providers.gemini import GeminiProvider
from app.providers.openai import OpenAIProvider
from app.providers.structured import ResilientStructuredProvider


def build_structured_provider(settings: Settings | None = None) -> ResilientStructuredProvider:
    config = settings or get_settings()
    primary = GeminiProvider(
        api_key=config.gemini_api_key,
        model=config.gemini_model,
        fallback_model=config.gemini_fallback_model,
        timeout_seconds=config.gemini_timeout_seconds,
        retry_attempts=config.gemini_retry_attempts,
    )
    secondary = None
    if config.openai_api_key and config.openai_api_key.strip():
        secondary = OpenAIProvider(
            api_key=config.openai_api_key,
            model=config.openai_model,
            timeout_seconds=config.gemini_timeout_seconds,
            retry_attempts=config.gemini_retry_attempts,
        )
    return ResilientStructuredProvider(primary, secondary)
