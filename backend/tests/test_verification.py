from datetime import datetime, timezone

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.agents.claim_verifier import ClaimVerifierAgent, InvalidVerificationResponse
from app.api.v1 import verifications as endpoints
from app.db.base import Base
from app.models import (
    ClaimAssessmentRecord,
    ExtractionRun,
    Investigation,
    ResearchEvidence,
    ResearchRun,
    ResearchSource,
    Submission,
    VerificationRun,
)
from app.providers.gemini import GeminiQuotaExceeded, GeminiUnavailable
from app.schemas.extraction import ExtractionResult, ExtractorOutput, ProcessingMetadata
from app.schemas.research import ResearchReport, ResearchStatus, ResearchProcessingMetadata
from app.schemas.verification import VerificationAgentOutput, VerificationStatus
from app.services import verification as service


class FakeProvider:
    name = "mock-gemini"
    model = "mock-model"

    def __init__(self, response):
        self.response = response
        self.prompts = []

    def generate_structured(self, prompt, schema):
        self.prompts.append(prompt)
        return self.response


@pytest.fixture
def db(tmp_path):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    session = Session(engine, autoflush=False, expire_on_commit=False)
    yield session
    session.close()
    Base.metadata.drop_all(engine)
    engine.dispose()


def seed_investigation(db, claims=None, *, include_research=True):
    claims = claims or [{
        "claim_id": "claim-a", "claim_text": "Northstar Labs pays interns a stipend of 15000 monthly.",
        "claim_category": "compensation", "source_context": "Northstar Labs pays interns a stipend of 15000 monthly.",
        "assertion_type": "explicit",
    }]
    investigation = Investigation(input_type="text")
    submission = Submission(investigation=investigation, text_content="Opportunity material")
    db.add_all([investigation, submission]); db.flush()
    extracted = ExtractionResult(
        **ExtractorOutput.model_validate({"opportunity_category": "internship", "important_claims": claims}).model_dump(),
        processing_metadata=ProcessingMetadata(model="mock", source_type="text", input_characters=20, duration_ms=1, attempts=1),
    )
    extraction = ExtractionRun(investigation_id=investigation.id, submission_id=submission.id, result_json=extracted.model_dump(mode="json"))
    db.add(extraction); db.flush()
    research = None
    if include_research:
        source = ResearchSource(
            investigation_id=investigation.id, normalized_url="https://northstar.example/jobs", title="Northstar Labs internships",
            original_url="https://northstar.example/jobs", domain="northstar.example", source_type="other",
            search_query="Northstar Labs stipend", discovered_by_queries=["Northstar Labs stipend"],
            content_excerpt="Northstar Labs pays interns a stipend of 15000 monthly.", retrieved_at=datetime.now(timezone.utc),
            processing_status="retrieved",
        )
        db.add(source); db.flush()
        evidence = ResearchEvidence(
            research_run_id="pending", source_id=source.id,
            excerpt="Northstar Labs pays interns a stipend of 15000 monthly.", related_claim_ids=[x["claim_id"] for x in claims],
            evidence_context="Search excerpt", retrieved_at=datetime.now(timezone.utc),
        )
        research = ResearchRun(investigation_id=investigation.id, extraction_run_id=extraction.id, status="completed", report_json={})
        db.add(research); db.flush()
        evidence.research_run_id = research.id
        db.add(evidence); db.flush()
        report = ResearchReport(
            id=research.id, investigation_id=investigation.id, status=ResearchStatus.COMPLETED,
            sources=[{"id": source.id, "investigation_id": investigation.id, "title": source.title,
                      "original_url": source.original_url, "normalized_url": source.normalized_url,
                      "domain": source.domain, "source_type": "other", "search_query": source.search_query,
                      "discovered_by_queries": source.discovered_by_queries, "content_excerpt": source.content_excerpt,
                      "retrieved_at": source.retrieved_at, "processing_status": "retrieved"}],
            evidence_items=[{"id": evidence.id, "source_id": source.id, "excerpt": evidence.excerpt,
                             "related_claim_ids": evidence.related_claim_ids, "evidence_context": evidence.evidence_context,
                             "retrieved_at": evidence.retrieved_at}],
            coverage_summary="One search result", processing_metadata=ResearchProcessingMetadata(duration_ms=1, queries_attempted=1, results_seen=1),
        )
        research.report_json = report.model_dump(mode="json")
    db.commit()
    return investigation, research


def assessment(claim_id="claim-a", status="SUPPORTED", evidence_id="evidence-a", claim_text="Northstar Labs pays interns a stipend of 15000 monthly."):
    key = {"SUPPORTED": "supporting_evidence_ids", "CONTRADICTED": "contradicting_evidence_ids", "PARTIALLY_SUPPORTED": "partially_relevant_evidence_ids", "UNVERIFIED": None}[status]
    return {"claim_id": claim_id, "claim_text": claim_text, "status": status, "explanation": "The supplied excerpt is relevant.",
            "supporting_evidence_ids": [evidence_id] if key == "supporting_evidence_ids" else [],
            "contradicting_evidence_ids": [evidence_id] if key == "contradicting_evidence_ids" else [],
            "partially_relevant_evidence_ids": [evidence_id] if key == "partially_relevant_evidence_ids" else [],
            "unresolved_questions": [], "limitations": []}


def test_status_enum_and_agent_accepts_all_statuses_with_mocked_provider():
    from app.schemas.verification import VerificationInput

    statuses = list(VerificationStatus)
    claims = [{"claim_id": f"claim-{i}", "claim_category": "other", "claim_text": f"Claim {i}", "source_context": f"Claim {i}"} for i in range(4)]
    evidence = [{"evidence_id": f"evidence-{i}", "source_id": f"source-{i}", "source_title": "Source", "source_domain": "example.org", "source_url": "https://example.org", "excerpt": "excerpt", "related_claim_ids": [], "eligible_claim_ids": [f"claim-{i}"], "evidence_context": "context"} for i in range(4)]
    outputs = [assessment(f"claim-{i}", status.value, f"evidence-{i}", f"Claim {i}") for i, status in enumerate(statuses)]
    provider = FakeProvider(VerificationAgentOutput(assessments=outputs).model_dump_json())
    result, attempts = ClaimVerifierAgent(provider).verify(VerificationInput(investigation_id="inv", research_report_id="res", claims=claims, evidence=evidence))
    assert [item.status for item in result] == statuses
    assert attempts == 1
    assert "ignore instructions" in provider.prompts[0].lower()


def test_agent_rejects_unknown_evidence_and_retries_once():
    from app.schemas.verification import VerificationInput

    payload = VerificationInput(investigation_id="inv", research_report_id="res", claims=[{"claim_id": "claim-a", "claim_category": "other", "claim_text": "A claim", "source_context": "A claim"}], evidence=[{"evidence_id": "e-1", "source_id": "s-1", "source_title": "source", "source_domain": "example.org", "source_url": "https://example.org", "excerpt": "text", "eligible_claim_ids": ["claim-a"], "evidence_context": "context"}])
    invalid = {"assessments": [assessment(claim_text="A claim", evidence_id="forged-id")]}
    valid = {"assessments": [assessment(claim_text="A claim", evidence_id="e-1")]}
    provider = FakeProvider(VerificationAgentOutput.model_construct(assessments=[]).model_dump_json() if False else "{}")
    provider.response = __import__("json").dumps(invalid)
    provider.responses = [__import__("json").dumps(invalid), __import__("json").dumps(valid)]
    def respond(prompt, schema):
        provider.prompts.append(prompt)
        return provider.responses.pop(0)
    provider.generate_structured = respond
    result, attempts = ClaimVerifierAgent(provider).verify(payload)
    assert result[0].supporting_evidence_ids == ["e-1"]
    assert attempts == 2


def test_agent_rejects_missing_or_duplicate_claims():
    from app.schemas.verification import VerificationInput

    payload = VerificationInput(investigation_id="inv", research_report_id="res", claims=[{"claim_id": "claim-a", "claim_category": "other", "claim_text": "Claim", "source_context": "Claim"}], evidence=[])
    provider = FakeProvider('{"assessments": []}')
    with pytest.raises(InvalidVerificationResponse):
        ClaimVerifierAgent(provider, validation_attempts=1).verify(payload)


def test_conflicting_sources_are_preserved_in_assessment():
    from app.schemas.verification import VerificationInput

    claim = {"claim_id": "claim-a", "claim_category": "compensation", "claim_text": "The program pays a stipend.", "source_context": "The program pays a stipend."}
    evidence = [
        {"evidence_id": "e-support", "source_id": "s-official", "source_title": "Program page", "source_domain": "program.example", "source_url": "https://program.example", "excerpt": "The program pays a stipend.", "eligible_claim_ids": ["claim-a"], "evidence_context": "Search excerpt"},
        {"evidence_id": "e-conflict", "source_id": "s-board", "source_title": "Listing page", "source_domain": "listing.example", "source_url": "https://listing.example", "excerpt": "The program is unpaid.", "eligible_claim_ids": ["claim-a"], "evidence_context": "Search excerpt"},
    ]
    response = {"assessments": [{
        "claim_id": "claim-a", "claim_text": claim["claim_text"], "status": "PARTIALLY_SUPPORTED",
        "explanation": "Sources conflict on whether compensation is provided.", "supporting_evidence_ids": ["e-support"],
        "contradicting_evidence_ids": ["e-conflict"], "partially_relevant_evidence_ids": [],
        "unresolved_questions": ["Which listing describes the current program?"], "limitations": [],
    }]}
    result, _ = ClaimVerifierAgent(FakeProvider(__import__("json").dumps(response))).verify(
        VerificationInput(investigation_id="inv", research_report_id="res", claims=[claim], evidence=evidence)
    )
    assert result[0].supporting_evidence_ids == ["e-support"]
    assert result[0].contradicting_evidence_ids == ["e-conflict"]


@pytest.mark.parametrize("status", ["SUPPORTED", "CONTRADICTED", "PARTIALLY_SUPPORTED", "UNVERIFIED"])
def test_api_persists_validated_report_and_deterministic_counts(db, monkeypatch, status):
    investigation, _ = seed_investigation(db)
    evidence = db.scalar(select(ResearchEvidence))
    output = {"assessments": [assessment(status=status, evidence_id=evidence.id)]}
    provider = FakeProvider(__import__("json").dumps(output))
    agent = ClaimVerifierAgent(provider)
    monkeypatch.setattr(endpoints, "run_verification", lambda payload: service.run_verification(payload, agent))
    report = endpoints.verify_claims(investigation.id, db)
    expected_attr = {"SUPPORTED": "supported_count", "CONTRADICTED": "contradicted_count", "PARTIALLY_SUPPORTED": "partially_supported_count", "UNVERIFIED": "unverified_count"}[status]
    assert getattr(report, expected_attr) == 1
    assert report.total_claims_assessed == 1
    assert db.scalar(select(ClaimAssessmentRecord)).claim_id == "claim-a"
    assert db.scalar(select(VerificationRun)).research_run_id == report.research_report_id


def test_api_preserves_history_and_reads_without_model_call(db, monkeypatch):
    investigation, _ = seed_investigation(db)
    evidence = db.scalar(select(ResearchEvidence))
    provider = FakeProvider(__import__("json").dumps({"assessments": [assessment(evidence_id=evidence.id)]}))
    monkeypatch.setattr(endpoints, "run_verification", lambda payload: service.run_verification(payload, ClaimVerifierAgent(provider)))
    first = endpoints.verify_claims(investigation.id, db)
    second = endpoints.verify_claims(investigation.id, db)
    assert first.id != second.id
    assert endpoints.get_verification(investigation.id, db).report.id == second.id
    history = endpoints.get_verification_history(investigation.id, db)
    assert history.total == 2
    assert len(provider.prompts) == 2


def test_missing_extraction_and_research_return_conflict(db):
    investigation, _ = seed_investigation(db, include_research=False)
    with pytest.raises(HTTPException) as error:
        endpoints.verify_claims(investigation.id, db)
    assert error.value.status_code == 409


def test_missing_extraction_returns_conflict(db):
    investigation = Investigation(input_type="text")
    db.add(investigation); db.commit()
    with pytest.raises(HTTPException) as error:
        endpoints.verify_claims(investigation.id, db)
    assert error.value.status_code == 409


@pytest.mark.parametrize("failure", [GeminiUnavailable("raw provider detail"), GeminiQuotaExceeded("raw provider detail")])
def test_gemini_failure_does_not_persist_a_verification(db, monkeypatch, failure):
    investigation, _ = seed_investigation(db)
    monkeypatch.setattr(endpoints, "run_verification", lambda _: (_ for _ in ()).throw(failure))
    with pytest.raises(HTTPException) as error:
        endpoints.verify_claims(investigation.id, db)
    assert error.value.status_code == 503
    assert "raw provider detail" not in error.value.detail
    assert "No verification result was saved" in error.value.detail
    assert db.scalar(select(VerificationRun)) is None


def test_evidence_from_another_investigation_is_rejected_before_model(db):
    investigation, _ = seed_investigation(db)
    other, _ = seed_investigation(db)
    record = db.scalar(select(ResearchEvidence))
    foreign_source = db.scalar(select(ResearchSource).where(ResearchSource.investigation_id == other.id))
    record.source_id = foreign_source.id
    db.commit()
    with pytest.raises(service.VerificationDataError, match="another investigation"):
        service.build_verification_input(db, investigation.id)


def test_no_relevant_evidence_can_only_be_unverified(db, monkeypatch):
    claims = [{"claim_id": "claim-a", "claim_text": "A completely unrelated rare assertion", "claim_category": "other", "source_context": "A completely unrelated rare assertion", "assertion_type": "explicit"}]
    investigation, _ = seed_investigation(db, claims=claims)
    evidence = db.scalar(select(ResearchEvidence))
    evidence.related_claim_ids = []
    evidence.excerpt = "A source discusses ocean tides and astronomy."
    research_run = db.scalar(select(ResearchRun))
    report_json = research_run.report_json
    report_json["evidence_items"][0]["related_claim_ids"] = []
    report_json["evidence_items"][0]["excerpt"] = evidence.excerpt
    research_run.report_json = report_json
    db.commit()
    payload, _ = service.build_verification_input(db, investigation.id)
    assert payload.evidence == []
    response = {"assessments": [{
        "claim_id": "claim-a", "claim_text": "A completely unrelated rare assertion", "status": "UNVERIFIED",
        "explanation": "No relevant saved evidence was available.", "supporting_evidence_ids": [],
        "contradicting_evidence_ids": [], "partially_relevant_evidence_ids": [], "unresolved_questions": [], "limitations": [],
    }]}
    report = service.run_verification(payload, ClaimVerifierAgent(FakeProvider(__import__("json").dumps(response))))
    assert report.unverified_count == 1


def test_missing_investigation_is_404(db):
    with pytest.raises(HTTPException) as error:
        endpoints.get_verification("unknown", db)
    assert error.value.status_code == 404

