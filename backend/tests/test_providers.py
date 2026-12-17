from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.providers.gemini import GeminiProviderError, GeminiUnavailable
from app.providers.openai import (
    OpenAIAuthenticationError,
    OpenAINotConfigured,
    OpenAIProvider,
    OpenAIProviderError,
    OpenAIRateLimited,
    OpenAIUnavailable,
)
from app.providers.structured import ResilientStructuredProvider
from app.schemas.extraction import ExtractorOutput
from app.services.providers import build_structured_provider


class FakeResponses:
    def __init__(self, parsed=None, error=None):
        self.parsed = parsed
        self.error = error
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(output_parsed=self.parsed, output_text=None)


class FakeOpenAIClient:
    def __init__(self, responses):
        self.responses = responses


class FakeGemini:
    name = "google-gemini"
    model = "gemini-test"

    def __init__(self, error=None, response=None):
        self.error = error
        self.response = response
        self.calls = 0

    def generate_structured(self, prompt, schema):
        self.calls += 1
        if self.error:
            raise self.error
        return self.response


def test_openai_structured_response_uses_pydantic_and_disables_storage():
    output = ExtractorOutput(opportunity_category="internship")
    responses = FakeResponses(parsed=output)
    provider = OpenAIProvider("test-key", model="gpt-test", client=FakeOpenAIClient(responses))

    raw = provider.generate_structured("Extract this.", ExtractorOutput)

    assert ExtractorOutput.model_validate_json(raw).opportunity_category == "internship"
    assert responses.calls[0]["model"] == "gpt-test"
    assert responses.calls[0]["text_format"] is ExtractorOutput
    assert responses.calls[0]["store"] is False


def test_openai_provider_requires_key_without_network_call():
    provider = OpenAIProvider(None)
    with pytest.raises(OpenAINotConfigured, match="OPENAI_API_KEY"):
        provider.generate_structured("prompt", ExtractorOutput)


@pytest.mark.parametrize(
    ("status_code", "error_type", "expected"),
    [
        (401, "APIStatusError", OpenAIAuthenticationError),
        (429, "RateLimitError", OpenAIRateLimited),
        (503, "InternalServerError", OpenAIUnavailable),
        (None, "APITimeoutError", OpenAIUnavailable),
    ],
)
def test_openai_provider_maps_failures_without_leaking_provider_details(status_code, error_type, expected):
    failure = type(error_type, (Exception,), {})("secret provider detail")
    failure.status_code = status_code
    provider = OpenAIProvider("test-key", client=FakeOpenAIClient(FakeResponses(error=failure)))

    with pytest.raises(expected) as error:
        provider.generate_structured("prompt", ExtractorOutput)
    assert "secret provider detail" not in str(error.value)


def test_resilient_provider_uses_openai_when_gemini_is_unavailable():
    output = ExtractorOutput(opportunity_category="internship")
    fallback = OpenAIProvider("test-key", model="gpt-test", client=FakeOpenAIClient(FakeResponses(parsed=output)))
    primary = FakeGemini(error=GeminiUnavailable("Gemini down"))
    provider = ResilientStructuredProvider(primary, fallback)

    result = ExtractorOutput.model_validate_json(provider.generate_structured("prompt", ExtractorOutput))

    assert result.opportunity_category == "internship"
    assert provider.name == "openai"
    assert provider.model == "gpt-test"
    assert primary.calls == 1


def test_resilient_provider_prefers_gemini_when_it_succeeds():
    output = ExtractorOutput(opportunity_category="internship").model_dump_json()
    primary = FakeGemini(response=output)
    fallback = OpenAIProvider("test-key", client=FakeOpenAIClient(FakeResponses(parsed=ExtractorOutput(opportunity_category="job"))))
    provider = ResilientStructuredProvider(primary, fallback)

    assert provider.generate_structured("prompt", ExtractorOutput) == output
    assert provider.name == "google-gemini"
    assert fallback._client.responses.calls == []


def test_resilient_provider_does_not_contact_openai_without_fallback_key():
    primary = FakeGemini(error=GeminiUnavailable("Gemini down"))
    provider = ResilientStructuredProvider(primary, None)

    with pytest.raises(GeminiUnavailable):
        provider.generate_structured("prompt", ExtractorOutput)


def test_openai_fallback_failure_is_safe_and_does_not_include_secret():
    primary = FakeGemini(error=GeminiUnavailable("Gemini down"))
    fallback = OpenAIProvider(
        "test-key",
        client=FakeOpenAIClient(FakeResponses(error=RuntimeError("secret provider detail"))),
    )
    provider = ResilientStructuredProvider(primary, fallback)

    with pytest.raises(GeminiProviderError) as error:
        provider.generate_structured("prompt", ExtractorOutput)
    assert "secret provider detail" not in str(error.value)


def test_provider_factory_adds_openai_only_when_configured():
    gemini_only = build_structured_provider(Settings(gemini_api_key="gemini-test", openai_api_key=None))
    with_fallback = build_structured_provider(Settings(gemini_api_key="gemini-test", openai_api_key="openai-test", openai_model="gpt-test"))

    assert isinstance(gemini_only, ResilientStructuredProvider)
    assert gemini_only.fallback is None
    assert isinstance(with_fallback.fallback, OpenAIProvider)
    assert with_fallback.fallback.model == "gpt-test"
