from pydantic import BaseModel

from app.providers.gemini import GeminiNotConfigured, GeminiProvider, GeminiProviderError, GeminiQuotaExceeded, GeminiUnavailable
from app.providers.openai import (
    OpenAIAuthenticationError,
    OpenAINotConfigured,
    OpenAIProvider,
    OpenAIProviderError,
    OpenAIRateLimited,
    OpenAIUnavailable,
)


class ResilientStructuredProvider:
    """Use Gemini first and OpenAI only when Gemini is unavailable or unconfigured."""

    def __init__(self, primary: GeminiProvider, fallback: OpenAIProvider | None = None):
        self.primary = primary
        self.fallback = fallback
        self._active = primary

    @property
    def name(self) -> str:
        return self._active.name

    @property
    def model(self) -> str:
        return self._active.model

    def generate_structured(self, prompt: str, schema: type[BaseModel]) -> str:
        try:
            result = self.primary.generate_structured(prompt, schema)
            self._active = self.primary
            return result
        except (GeminiNotConfigured, GeminiQuotaExceeded, GeminiUnavailable) as primary_error:
            if self.fallback is None:
                raise
            try:
                result = self.fallback.generate_structured(prompt, schema)
                self._active = self.fallback
                return result
            except OpenAINotConfigured:
                raise primary_error
            except OpenAIAuthenticationError as exc:
                raise GeminiNotConfigured(str(exc)) from None
            except OpenAIRateLimited as exc:
                raise GeminiQuotaExceeded(
                    "Gemini was unavailable and the configured OpenAI fallback reached its rate limit or quota. No result was saved."
                ) from None
            except (OpenAIUnavailable, OpenAIProviderError) as exc:
                raise GeminiProviderError(
                    "Gemini was unavailable and the configured OpenAI fallback could not complete the request. No result was saved."
                ) from None
