import re
import time
from collections import Counter
from typing import Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.claim_verifier import ClaimVerifierAgent
from app.core.config import Settings
from app.models import ExtractionRun, Investigation, ResearchEvidence, ResearchRun, ResearchSource
from app.services.providers import build_structured_provider
from app.schemas.extraction import ExtractionResult
from app.schemas.research import ResearchReport
from app.schemas.verification import (
    ClaimAssessment,
    VerificationEvidenceInput,
    VerificationInput,
    VerificationProcessingMetadata,
    VerificationReport,
    VerificationStatus,
)


class VerificationPrerequisiteError(ValueError):
    pass


class VerificationDataError(ValueError):
    pass


class Agent(Protocol):
    provider: object

    def verify(self, payload: VerificationInput) -> tuple[list[ClaimAssessment], int]: ...


def build_verifier_agent(settings: Settings | None = None) -> ClaimVerifierAgent:
    return ClaimVerifierAgent(build_structured_provider(settings))


def build_verification_input(db: Session, investigation_id: str) -> tuple[VerificationInput, ResearchRun]:
    investigation = db.get(Investigation, investigation_id)
    if investigation is None:
        raise VerificationPrerequisiteError("Investigation not found.")

    extraction_run = db.scalar(
        select(ExtractionRun).where(ExtractionRun.investigation_id == investigation_id)
        .order_by(ExtractionRun.created_at.desc()).limit(1)
    )
    if extraction_run is None:
        raise VerificationPrerequisiteError("Run opportunity extraction before claim verification.")
    try:
        extraction = ExtractionResult.model_validate(extraction_run.result_json)
    except Exception:
        raise VerificationDataError("The saved extraction is invalid. Run extraction again before verification.") from None

    research_run = db.scalar(
        select(ResearchRun).where(
            ResearchRun.investigation_id == investigation_id,
            ResearchRun.extraction_run_id == extraction_run.id,
        ).order_by(ResearchRun.created_at.desc()).limit(1)
    )
    if research_run is None:
        raise VerificationPrerequisiteError("Run public research for the latest extraction before claim verification.")
    try:
        report = ResearchReport.model_validate(research_run.report_json)
    except Exception:
        raise VerificationDataError("The saved research report is invalid. Run research again before verification.") from None
    if report.id != research_run.id or report.investigation_id != investigation_id:
        raise VerificationDataError("The saved research report does not match this investigation.")

    evidence_records = db.scalars(
        select(ResearchEvidence).where(ResearchEvidence.research_run_id == research_run.id)
    ).all()
    source_ids = {item.source_id for item in evidence_records}
    sources = db.scalars(
        select(ResearchSource).where(ResearchSource.id.in_(source_ids))
    ).all() if source_ids else []
    source_by_id = {item.id: item for item in sources}
    if any(item.investigation_id != investigation_id for item in sources):
        raise VerificationDataError("Research evidence contains a source from another investigation.")
    report_evidence = {item.id: item for item in report.evidence_items}
    report_sources = {item.id: item for item in report.sources}
    claims = extraction.important_claims
    claim_ids = {item.claim_id for item in claims}
    evidence_inputs = []
    for record in evidence_records:
        source = source_by_id.get(record.source_id)
        matching_report_evidence = report_evidence.get(record.id)
        if source is None or matching_report_evidence is None:
            raise VerificationDataError("A saved evidence item is missing its source or report reference.")
        if matching_report_evidence.source_id != source.id:
            raise VerificationDataError("A saved evidence item has an inconsistent source reference.")
        report_source = report_sources.get(source.id)
        if report_source is None or report_source.investigation_id not in {None, investigation_id}:
            raise VerificationDataError("A saved report source does not belong to this investigation.")
        if (matching_report_evidence.excerpt != record.excerpt
                or matching_report_evidence.related_claim_ids != (record.related_claim_ids or [])):
            raise VerificationDataError("A saved evidence item does not match the research report snapshot.")
        if not set(record.related_claim_ids or []) <= claim_ids:
            raise VerificationDataError("A research evidence item references an unknown extracted claim.")
        evidence_inputs.append(VerificationEvidenceInput(
            evidence_id=record.id,
            source_id=source.id,
            source_title=report_source.title,
            source_domain=report_source.domain,
            source_url=report_source.original_url,
            source_type=report_source.source_type.value,
            search_query=report_source.search_query,
            source_relevance_score=report_source.relevance_score,
            publication_date=report_source.publication_date,
            source_retrieved_at=report_source.retrieved_at,
            excerpt=record.excerpt,
            related_claim_ids=record.related_claim_ids or [],
            evidence_context=record.evidence_context,
            evidence_retrieved_at=record.retrieved_at,
        ))

    eligible_by_id = _relevant_evidence(claims, evidence_inputs)
    scoped = [item.model_copy(update={"eligible_claim_ids": eligible_by_id.get(item.evidence_id, [])})
              for item in evidence_inputs if eligible_by_id.get(item.evidence_id)]
    payload = VerificationInput(
        investigation_id=investigation_id,
        research_report_id=research_run.id,
        claims=[{
            "claim_id": claim.claim_id,
            "claim_category": claim.claim_category,
            "claim_text": claim.claim_text,
            "source_context": claim.source_context,
        } for claim in claims],
        evidence=scoped,
    )
    return payload, research_run


def run_verification(payload: VerificationInput, agent: Agent | None = None) -> VerificationReport:
    verifier = agent or build_verifier_agent()
    started = time.perf_counter()
    if payload.claims:
        assessments, attempts = verifier.verify(payload)
    else:
        assessments, attempts = [], 1
    # Agent validation is a second boundary: counts are derived only from validated output.
    known_claims = {item.claim_id: item.claim_text for item in payload.claims}
    allowed_evidence = {item.evidence_id: set(item.eligible_claim_ids) for item in payload.evidence}
    if len({item.claim_id for item in assessments}) != len(known_claims) or {item.claim_id for item in assessments} != set(known_claims):
        raise VerificationDataError("Verification did not assess every claim exactly once.")
    for item in assessments:
        if known_claims.get(item.claim_id) != item.claim_text:
            raise VerificationDataError("Verification returned a claim that does not match the saved extraction.")
        refs = item.supporting_evidence_ids + item.contradicting_evidence_ids + item.partially_relevant_evidence_ids
        if any(ref not in allowed_evidence or item.claim_id not in allowed_evidence[ref] for ref in refs):
            raise VerificationDataError("Verification returned an unsupported evidence reference.")
        if item.status == VerificationStatus.SUPPORTED and not item.supporting_evidence_ids:
            raise VerificationDataError("A supported assessment must cite supporting evidence.")
        if item.status == VerificationStatus.CONTRADICTED and not item.contradicting_evidence_ids:
            raise VerificationDataError("A contradicted assessment must cite contradicting evidence.")
        if not any(item.claim_id in eligible for eligible in allowed_evidence.values()) and (
            item.status != VerificationStatus.UNVERIFIED or refs
        ):
            raise VerificationDataError("A claim without relevant evidence must be unverified and cite no evidence.")
    counts = Counter(item.status for item in assessments)
    limitations = [
        "Assessments compare submitted claims with saved search-result excerpts only; the original source pages were not independently fetched.",
        "Search ranking is not an authority or credibility assessment. These claim assessments do not determine whether an organization or opportunity is authentic.",
    ]
    if not payload.evidence:
        limitations.append("No relevant saved research excerpts were available for the claims; these assessments should remain unverified.")
    summary = (
        f"Assessed {len(assessments)} extracted claims using {len(payload.evidence)} relevant saved research excerpts. "
        "This is an evidence comparison, not an authenticity or fraud verdict."
    )
    metadata = VerificationProcessingMetadata(
        provider=getattr(verifier.provider, "name", "google-gemini"),
        model=getattr(verifier.provider, "model", "configured Gemini model"),
        duration_ms=max(0, round((time.perf_counter() - started) * 1000)),
        attempts=attempts,
    )
    return VerificationReport(
        investigation_id=payload.investigation_id,
        research_report_id=payload.research_report_id,
        assessments=assessments,
        total_claims_assessed=len(assessments),
        supported_count=counts[VerificationStatus.SUPPORTED],
        contradicted_count=counts[VerificationStatus.CONTRADICTED],
        partially_supported_count=counts[VerificationStatus.PARTIALLY_SUPPORTED],
        unverified_count=counts[VerificationStatus.UNVERIFIED],
        coverage_summary=summary,
        limitations=limitations,
        processing_metadata=metadata,
    )


def _relevant_evidence(claims, evidence_items: list[VerificationEvidenceInput], max_per_claim: int = 15) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for claim in claims:
        exact = [item for item in evidence_items if claim.claim_id in item.related_claim_ids]
        exact_ids = {item.evidence_id for item in exact}
        other = [item for item in evidence_items if item.evidence_id not in exact_ids and _lexically_relevant(claim.claim_text, item)]
        selected = exact[:max_per_claim]
        selected_ids = {item.evidence_id for item in selected}
        selected.extend(item for item in other if item.evidence_id not in selected_ids and len(selected) < max_per_claim)
        for item in selected:
            result.setdefault(item.evidence_id, []).append(claim.claim_id)
    return result


def _lexically_relevant(claim_text: str, item: VerificationEvidenceInput) -> bool:
    stop = {"about", "after", "among", "because", "being", "from", "have", "into", "more", "must", "only", "that", "their", "there", "these", "they", "this", "will", "with", "your", "the", "and", "for", "are", "was", "were", "has", "had", "its", "per"}
    tokens = lambda text: {word for word in re.findall(r"[a-z0-9₹]+", text.casefold()) if len(word) > 2 and word not in stop}
    claim_tokens = tokens(claim_text)
    evidence_tokens = tokens(f"{item.source_title} {item.source_domain} {item.excerpt}")
    overlap = claim_tokens & evidence_tokens
    return len(overlap) >= 2 and len(overlap) / max(len(claim_tokens), 1) >= 0.2
