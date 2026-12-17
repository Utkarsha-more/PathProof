import hashlib
import io

import pymupdf
import pytest
from google.genai import errors as genai_errors
from fastapi import HTTPException, UploadFile
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool
from starlette.datastructures import Headers

from app.api.v1 import router as endpoints
from app.api.v1 import extractions as extraction_endpoints
from app.agents.extractor import ExtractorAgent, InvalidExtractionResponse
from app.core.config import Settings
from app.db.base import Base
from app.models import ExtractionRun
from app.providers.gemini import GeminiNotConfigured, GeminiProvider, GeminiProviderError, GeminiQuotaExceeded, GeminiUnavailable, _gemini_response_schema
from app.schemas.extraction import ExtractorOutput, OpportunityCategory
from app.schemas.investigation import InvestigationCreate
from app.services import url_validation


@pytest.fixture
def db_and_uploads(tmp_path, monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    db = Session(engine, autoflush=False, expire_on_commit=False)
    settings = Settings(database_url="sqlite://", upload_dir=str(tmp_path / "uploads"), max_upload_size_mb=2)
    monkeypatch.setattr(endpoints, "get_settings", lambda: settings)
    yield db, tmp_path
    db.close()
    Base.metadata.drop_all(engine)
    engine.dispose()


def pdf_upload(filename: str, content: bytes, content_type: str = "application/pdf") -> UploadFile:
    return UploadFile(filename=filename, file=io.BytesIO(content), headers=Headers({"content-type": content_type}))


def test_health_endpoint():
    assert endpoints.health()["status"] == "ok"
    assert "version" in endpoints.health()


def test_local_frontend_cors_accepts_both_loopback_hostnames():
    settings = Settings(backend_cors_origins="http://localhost:5173")
    assert "http://localhost:5173" in settings.cors_origins
    assert "http://127.0.0.1:5173" in settings.cors_origins


def test_successful_text_investigation(db_and_uploads):
    db, _ = db_and_uploads
    created = endpoints.create_investigation(InvestigationCreate(text="Research internship with stipend"), db)
    assert created.input_type == "text"
    assert created.status == "submitted"
    assert created.submissions[0].text_content == "Research internship with stipend"


def test_successful_public_url_investigation(db_and_uploads):
    db, _ = db_and_uploads
    created = endpoints.create_investigation(InvestigationCreate(url="https://8.8.8.8/program"), db)
    assert created.input_type == "url"
    assert created.submissions[0].source_url == "https://8.8.8.8/program"


@pytest.mark.parametrize("payload", [{}, {"text": " "}, {"text": "a", "url": "https://8.8.8.8"}])
def test_invalid_empty_or_ambiguous_submission(payload):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        InvestigationCreate(**payload)


def test_investigation_list_and_detail(db_and_uploads):
    db, _ = db_and_uploads
    created = endpoints.create_investigation(InvestigationCreate(text="An opportunity"), db)
    listing = endpoints.list_investigations(db)
    assert listing.total == 1
    assert listing.items[0].id == created.id
    detail = endpoints.get_investigation(created.id, db)
    assert detail.submissions[0].text_content == "An opportunity"


def test_unknown_investigation_id_returns_404(db_and_uploads):
    db, _ = db_and_uploads
    with pytest.raises(HTTPException) as error:
        endpoints.get_investigation("missing-id", db)
    assert error.value.status_code == 404


def test_invalid_pdf_upload_is_rejected(db_and_uploads):
    db, _ = db_and_uploads
    investigation = endpoints.create_investigation(InvestigationCreate(text="Upload target"), db)
    with pytest.raises(HTTPException) as error:
        endpoints.upload_pdf(investigation.id, pdf_upload("bad.pdf", b"not a PDF"), db)
    assert error.value.status_code == 415


def test_pdf_upload_extracts_text_and_stores_hash(db_and_uploads):
    db, temp_dir = db_and_uploads
    investigation = endpoints.create_investigation(InvestigationCreate(input_type="pdf"), db)
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Research internship with a stipend")
    content = document.tobytes()
    document.close()

    result = endpoints.upload_pdf(investigation.id, pdf_upload("opportunity.pdf", content), db)
    repeated = endpoints.upload_pdf(investigation.id, pdf_upload("opportunity.pdf", content), db)
    detail = endpoints.get_investigation(investigation.id, db)
    saved = detail.submissions[0]
    assert result.extracted_text_length > 0
    assert "Research internship" in saved.text_content
    assert saved.file_hash == hashlib.sha256(content).hexdigest()
    assert saved.uploaded_filename == "opportunity.pdf"
    assert repeated.submission_id == result.submission_id
    assert len(detail.submissions) == 1
    assert len(list((temp_dir / "uploads").glob("*.pdf"))) == 1


@pytest.mark.parametrize("url", ["http://localhost/admin", "http://127.0.0.1", "http://10.1.2.3", "file:///etc/passwd", "https://user:pass@8.8.8.8"])
def test_url_validation_rejects_unsafe_destinations(url):
    with pytest.raises(url_validation.UnsafeURLError):
        url_validation.validate_public_url(url)


def test_url_validation_rejects_private_dns_results(monkeypatch):
    monkeypatch.setattr(url_validation.socket, "getaddrinfo", lambda *args, **kwargs: [(None, None, None, None, ("10.0.0.5", 443))])
    with pytest.raises(url_validation.UnsafeURLError, match="Private and reserved"):
        url_validation.validate_public_url("https://internal.example")


def extraction_payload(**updates):
    payload = {
        "opportunity_category": "internship",
        "organization_name": "Northstar Labs",
        "important_claims": [{
            "claim_id": "claim-1",
            "claim_text": "The internship pays ₹15,000 per month.",
            "claim_category": "compensation",
            "source_context": "The internship pays ₹15,000 per month.",
            "assertion_type": "explicit",
        }],
    }
    payload.update(updates)
    return payload


class FakeStructuredProvider:
    name = "test-provider"
    model = "test-model"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate_structured(self, prompt, schema):
        self.calls.append((prompt, schema))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def test_extraction_schema_validates_and_defaults_missing_optional_fields():
    output = ExtractorOutput.model_validate(extraction_payload())
    assert output.opportunity_category == OpportunityCategory.INTERNSHIP
    assert output.opportunity_title is None
    assert output.fees_or_payment_requirements is None
    assert output.eligibility_criteria is None
    assert output.important_claims[0].assertion_type == "explicit"


def test_extraction_schema_rejects_invalid_category_and_duplicate_claim_ids():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ExtractorOutput.model_validate(extraction_payload(opportunity_category="unknown"))
    duplicated = extraction_payload(important_claims=[
        extraction_payload()["important_claims"][0], extraction_payload()["important_claims"][0]
    ])
    with pytest.raises(ValidationError, match="Claim IDs must be unique"):
        ExtractorOutput.model_validate(duplicated)


def test_extractor_agent_success_with_mocked_provider_and_source_context():
    source = "Northstar Labs offers an internship. The internship pays ₹15,000 per month."
    provider = FakeStructuredProvider([ExtractorOutput.model_validate(extraction_payload()).model_dump_json()])
    result = ExtractorAgent(provider).extract(source, "text")
    assert result.organization_name == "Northstar Labs"
    assert result.processing_metadata.provider == "test-provider"
    assert result.processing_metadata.attempts == 1
    assert result.important_claims[0].source_context in source


def test_extractor_agent_retries_invalid_json_then_returns_valid_result():
    source = "Northstar Labs offers an internship. The internship pays ₹15,000 per month."
    valid = ExtractorOutput.model_validate(extraction_payload()).model_dump_json()
    provider = FakeStructuredProvider(["not JSON", valid])
    result = ExtractorAgent(provider).extract(source, "pdf")
    assert result.processing_metadata.attempts == 2
    assert len(provider.calls) == 2


def test_extractor_agent_rejects_persistently_invalid_or_unmatched_source_context():
    source = "A summer internship is available."
    with pytest.raises(InvalidExtractionResponse):
        ExtractorAgent(FakeStructuredProvider(["{", "{"])).extract(source, "text")
    hallucinated_context = extraction_payload(important_claims=[{
        **extraction_payload()["important_claims"][0], "source_context": "Unsupported wording"
    }])
    response = ExtractorOutput.model_validate(hallucinated_context).model_dump_json()
    with pytest.raises(InvalidExtractionResponse):
        ExtractorAgent(FakeStructuredProvider([response, response])).extract(source, "text")


def test_gemini_provider_requires_api_key_without_external_call():
    provider = GeminiProvider(api_key=None, model="gemini-test")
    with pytest.raises(GeminiNotConfigured, match="GEMINI_API_KEY"):
        provider.generate_structured("prompt", ExtractorOutput)


def test_gemini_request_schema_omits_unsupported_additional_properties():
    schema = _gemini_response_schema(ExtractorOutput)

    def has_additional_properties(value):
        if isinstance(value, dict):
            return "additionalProperties" in value or any(has_additional_properties(child) for child in value.values())
        if isinstance(value, list):
            return any(has_additional_properties(child) for child in value)
        return False

    assert not has_additional_properties(schema)
    assert ExtractorOutput.model_config["extra"] == "forbid"


def test_gemini_provider_handles_mocked_response_quota_and_network_failure():
    class FakeModels:
        def __init__(self, result=None, error=None):
            self.result = result
            self.error = error

        def generate_content(self, **kwargs):
            if self.error:
                raise self.error
            return self.result

    class FakeClient:
        def __init__(self, models):
            self.models = models

    valid = ExtractorOutput.model_validate(extraction_payload()).model_dump_json()
    provider = GeminiProvider(None, "gemini-test", client=FakeClient(FakeModels(type("Response", (), {"text": valid})())))
    assert provider.generate_structured("prompt", ExtractorOutput) == valid

    quota_provider = GeminiProvider(None, "gemini-test", client=FakeClient(FakeModels(error=genai_errors.APIError(429, {"message": "quota"}))))
    with pytest.raises(GeminiQuotaExceeded):
        quota_provider.generate_structured("prompt", ExtractorOutput)
    invalid_key_provider = GeminiProvider(None, "gemini-test", client=FakeClient(FakeModels(error=genai_errors.APIError(401, {"error": {"status": "UNAUTHENTICATED", "message": "secret-free test detail"}}))))
    with pytest.raises(GeminiNotConfigured, match="API key"):
        invalid_key_provider.generate_structured("prompt", ExtractorOutput)
    invalid_schema_provider = GeminiProvider(None, "gemini-test", client=FakeClient(FakeModels(error=genai_errors.APIError(400, {"error": {"status": "INVALID_ARGUMENT", "message": "provider detail"}}))))
    with pytest.raises(GeminiUnavailable, match="structured response schema"):
        invalid_schema_provider.generate_structured("prompt", ExtractorOutput)
    overloaded_provider = GeminiProvider(None, "gemini-test", client=FakeClient(FakeModels(error=genai_errors.APIError(503, {"error": {"status": "UNAVAILABLE", "message": "provider detail"}}))))
    with pytest.raises(GeminiUnavailable, match="temporarily at capacity"):
        overloaded_provider.generate_structured("prompt", ExtractorOutput)
    unavailable_provider = GeminiProvider(None, "gemini-test", client=FakeClient(FakeModels(error=TimeoutError("private detail"))))
    with pytest.raises(GeminiUnavailable) as error:
        unavailable_provider.generate_structured("prompt", ExtractorOutput)
    assert "private detail" not in str(error.value)


@pytest.mark.parametrize("status_code", [400, 429, 503, 504])
def test_gemini_provider_uses_fallback_model_after_primary_capacity_error(status_code):
    valid = ExtractorOutput.model_validate(extraction_payload()).model_dump_json()

    class FallbackModels:
        def __init__(self):
            self.models = []

        def generate_content(self, *, model, **kwargs):
            self.models.append(model)
            if model == "gemini-primary":
                detail = (
                    {"status": "UNAVAILABLE"} if status_code in {503, 504}
                    else {"status": "RESOURCE_EXHAUSTED"} if status_code == 429
                    else {"status": "INVALID_ARGUMENT"}
                )
                raise genai_errors.APIError(status_code, {"error": detail})
            return type("Response", (), {"text": valid})()

    models = FallbackModels()
    provider = GeminiProvider(
        None,
        "gemini-primary",
        fallback_model="gemini-fallback",
        client=type("Client", (), {"models": models})(),
    )

    assert provider.generate_structured("prompt", ExtractorOutput) == valid
    assert models.models == ["gemini-primary", "gemini-fallback"]
    assert provider.model == "gemini-fallback"


def test_extraction_results_are_saved_and_retrieved(db_and_uploads, monkeypatch):
    db, _ = db_and_uploads
    investigation = endpoints.create_investigation(InvestigationCreate(text="Northstar Labs offers an internship."), db)
    payload = extraction_payload(important_claims=[])
    agent = ExtractorAgent(FakeStructuredProvider([ExtractorOutput.model_validate(payload).model_dump_json()]))
    monkeypatch.setattr(extraction_endpoints, "build_extractor_agent", lambda settings: agent)

    created = extraction_endpoints.extract_investigation(investigation.id, db)
    saved = db.query(ExtractionRun).filter_by(investigation_id=investigation.id).one()
    retrieved = extraction_endpoints.get_extraction(investigation.id, db)

    assert created.result.organization_name == "Northstar Labs"
    assert saved.result_json["opportunity_category"] == "internship"
    assert retrieved.extraction.id == created.id
    assert retrieved.extraction.result.processing_metadata.provider == "test-provider"


def test_extraction_requires_content_for_url_and_returns_missing_key_error(db_and_uploads, monkeypatch):
    db, _ = db_and_uploads
    url_investigation = endpoints.create_investigation(InvestigationCreate(url="https://8.8.8.8/program"), db)
    with pytest.raises(HTTPException) as url_error:
        extraction_endpoints.extract_investigation(url_investigation.id, db)
    assert url_error.value.status_code == 409
    assert "has not been retrieved" in url_error.value.detail

    text_investigation = endpoints.create_investigation(InvestigationCreate(text="A program is offered."), db)
    monkeypatch.setattr(extraction_endpoints, "build_extractor_agent", lambda settings: ExtractorAgent(GeminiProvider(None, "gemini-test")))
    with pytest.raises(HTTPException) as key_error:
        extraction_endpoints.extract_investigation(text_investigation.id, db)
    assert key_error.value.status_code == 503
    assert "GEMINI_API_KEY" in key_error.value.detail
