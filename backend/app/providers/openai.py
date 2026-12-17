import logging
from typing import Protocol

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class OpenAIProviderError(RuntimeError):
    """Safe OpenAI failure that never includes request contents or credentials."""


class OpenAINotConfigured(OpenAIProviderError):
    pass


class OpenAIAuthenticationError(OpenAIProviderError):
    pass


class OpenAIRateLimited(OpenAIProviderError):
    pass


class OpenAIUnavailable(OpenAIProviderError):
    pass


class ResponsesClient(Protocol):
    def parse(self, **kwargs): ...


class OpenAIProvider:
    name = "openai"

    def __init__(
        self,
        api_key: str | None,
        model: str = "gpt-5.4-mini",
        timeout_seconds: float = 45,
        retry_attempts: int = 3,
        client=None,
    ):
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if retry_attempts < 1 or retry_attempts > 5:
            raise ValueError("retry_attempts must be between 1 and 5")
        self._api_key = api_key.strip() if api_key else None
        self.model = model
        self._timeout_seconds = timeout_seconds
        self._retry_attempts = retry_attempts
        self._client = client

    def generate_structured(self, prompt: str, schema: type[BaseModel]) -> str:
        if not self._api_key and self._client is None:
            raise OpenAINotConfigured("Set OPENAI_API_KEY in the backend .env to enable the OpenAI fallback.")
        try:
            client = self._get_client()
            response = client.responses.parse(
                model=self.model,
                input=prompt,
                text_format=schema,
                store=False,
            )
            parsed = getattr(response, "output_parsed", None)
            if isinstance(parsed, BaseModel):
                return parsed.model_dump_json()
            if parsed is not None:
                return schema.model_validate(parsed).model_dump_json()
            output_text = getattr(response, "output_text", None)
            if output_text:
                # Keep the same strict local validation boundary as the Gemini adapter.
                return schema.model_validate_json(output_text).model_dump_json()
            raise OpenAIProviderError("OpenAI returned no structured output.")
        except OpenAIProviderError:
            raise
        except Exception as exc:
            status_code = getattr(exc, "status_code", None)
            error_type = type(exc).__name__
            if status_code == 401 or status_code == 403:
                raise OpenAIAuthenticationError("OpenAI rejected the fallback API key or project access. Check OPENAI_API_KEY and API access.") from None
            if status_code == 429 or error_type == "RateLimitError":
                raise OpenAIRateLimited("OpenAI rate limits or project quota were reached for the fallback request.") from None
            if status_code is not None and status_code >= 500:
                raise OpenAIUnavailable("OpenAI is temporarily unavailable for the fallback request.") from None
            if error_type in {"APITimeoutError", "APIConnectionError", "TimeoutError", "ConnectionError"}:
                raise OpenAIUnavailable("OpenAI could not be reached for the fallback request.") from None
            if error_type == "ModuleNotFoundError":
                raise OpenAIProviderError("The OpenAI SDK is missing. Install the backend requirements before enabling OPENAI_API_KEY.") from None
            logger.warning("OpenAI structured request failed with %s", error_type)
            raise OpenAIProviderError("OpenAI could not complete the structured fallback request.") from None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self._api_key,
                timeout=self._timeout_seconds,
                max_retries=self._retry_attempts - 1,
            )
        return self._client
