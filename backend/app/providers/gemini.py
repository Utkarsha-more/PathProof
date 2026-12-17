import logging

from google import genai
from google.genai import errors, types
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class GeminiProviderError(RuntimeError):
    """Safe provider failure without raw response or credential details."""


class GeminiNotConfigured(GeminiProviderError):
    pass


class GeminiQuotaExceeded(GeminiProviderError):
    pass


class GeminiUnavailable(GeminiProviderError):
    pass


class GeminiProvider:
    name = "google-gemini"

    def __init__(
        self,
        api_key: str | None,
        model: str,
        timeout_seconds: float = 45,
        retry_attempts: int = 3,
        client=None,
        fallback_model: str | None = None,
    ):
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if retry_attempts < 1 or retry_attempts > 5:
            raise ValueError("retry_attempts must be between 1 and 5")
        self.model = model
        self._fallback_model = fallback_model.strip() if fallback_model else None
        self._api_key = api_key.strip() if api_key else None
        self._timeout_ms = int(timeout_seconds * 1000)
        self._retry_attempts = retry_attempts
        self._client = client

    def generate_structured(self, prompt: str, schema: type[BaseModel]) -> str:
        if self._client is None:
            if not self._api_key:
                raise GeminiNotConfigured("Gemini is not configured. Set GEMINI_API_KEY in the backend environment.")
            retry_options = types.HttpRetryOptions(
                attempts=self._retry_attempts,
                initial_delay=0.5,
                max_delay=4.0,
                http_status_codes=[408, 429, 500, 502, 503, 504],
            )
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(timeout=self._timeout_ms, retry_options=retry_options),
            )
        try:
            try:
                response = self._generate(prompt, schema, self.model)
            except errors.APIError as exc:
                status_code = getattr(exc, "code", None)
                if status_code not in {400, 429, 503, 504} or not self._fallback_model or self._fallback_model == self.model:
                    raise
                logger.info("Primary Gemini model rejected the request or is unavailable; trying configured fallback model")
                response = self._generate(prompt, schema, self._fallback_model)
                self.model = self._fallback_model
            if not response.text:
                raise GeminiProviderError("Gemini returned an empty response.")
            return response.text
        except GeminiProviderError:
            raise
        except errors.APIError as exc:
            if getattr(exc, "code", None) == 429:
                raise GeminiQuotaExceeded("Gemini quota is unavailable. Please retry later.") from None
            api_error = exc.details.get("error", {}) if isinstance(exc.details, dict) else {}
            api_status = api_error.get("status") or getattr(exc, "status", None)
            if getattr(exc, "code", None) in {401, 403} or api_status in {"UNAUTHENTICATED", "PERMISSION_DENIED", "API_KEY_INVALID"}:
                raise GeminiNotConfigured("Gemini rejected the API key or its access. Check the key and Gemini API access in Google AI Studio.") from None
            if getattr(exc, "code", None) == 503 or api_status == "UNAVAILABLE":
                raise GeminiUnavailable("Gemini is temporarily at capacity. Please retry in a minute; no extraction result was saved.") from None
            if getattr(exc, "code", None) == 400:
                logger.warning("Gemini rejected the request configuration (%s)", api_status or "invalid argument")
                raise GeminiUnavailable("Gemini rejected the model or structured response schema. Check the Gemini model and request schema configuration.") from None
            logger.warning("Gemini API request failed with status %s", getattr(exc, "code", "unknown"))
            raise GeminiUnavailable("Gemini could not process this extraction right now.") from None
        except Exception as exc:
            logger.warning("Gemini request failed with %s", type(exc).__name__)
            raise GeminiUnavailable("Gemini could not be reached. Please retry later.") from None

    def _generate(self, prompt: str, schema: type[BaseModel], model: str):
        return self._client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_json_schema=_gemini_response_schema(schema),
            ),
        )


def _gemini_response_schema(schema: type[BaseModel]) -> dict:
    """Return supported JSON Schema for Gemini while keeping local validation strict."""
    supported_keywords = {
        "$id", "$defs", "$ref", "$anchor", "type", "format", "title", "description",
        "enum", "items", "prefixItems", "minItems", "maxItems", "minimum", "maximum",
        "anyOf", "oneOf", "properties", "additionalProperties", "required", "propertyOrdering",
    }

    def clean_schema(value):
        if isinstance(value, list):
            return [clean_schema(item) for item in value]
        if not isinstance(value, dict):
            return value

        cleaned = {}
        for key, child in value.items():
            if key not in supported_keywords:
                continue
            if key in {"$defs", "properties"} and isinstance(child, dict):
                cleaned[key] = {name: clean_schema(definition) for name, definition in child.items()}
            elif key in {"items", "additionalProperties"} and isinstance(child, dict):
                cleaned[key] = clean_schema(child)
            elif key in {"anyOf", "oneOf", "prefixItems"} and isinstance(child, list):
                cleaned[key] = [clean_schema(part) for part in child]
            else:
                cleaned[key] = child
        return cleaned

    return clean_schema(schema.model_json_schema())
