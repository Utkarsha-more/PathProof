from typing import Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.risk_analyst import RiskAnalysisAgent
from app.core.config import Settings
from app.models import (
    ExtractionRun,
    Investigation,
    ResearchEvidence,
    ResearchRun,
    ResearchSource,
    Submission,
    VerificationRun,
)
from app.schemas.extraction import ExtractionResult
from app.schemas.research import ResearchReport
from app.schemas.risk_analysis import RiskAnalysisContext, RiskAnalysisReport
from app.schemas.verification import VerificationReport
from app.services.providers import build_structured_provider


class RiskAnalysisPrerequisiteError(ValueError):
    def __init__(self, message: str, missing: list[str] | None = None):
        self.missing = missing or [message]
        super().__init__(message)


class RiskAnalysisDataError(ValueError):
    pass


class Agent(Protocol):
    def analyze(self, context: RiskAnalysisContext) -> RiskAnalysisReport: ...


def build_risk_analysis_agent(settings: Settings | None = None) -> RiskAnalysisAgent:
    return RiskAnalysisAgent(build_structured_provider(settings))


def missing_risk_prerequisites(db: Session, investigation_id: str) -> list[str]:
    """Return actionable blockers without running any upstream agent."""
    try:
        build_risk_analysis_context(db, investigation_id)
    except RiskAnalysisPrerequisiteError as exc:
        return exc.missing
    except RiskAnalysisDataError as exc:
        return [str(exc)]
    return []


def build_risk_analysis_context(db: Session, investigation_id: str) -> RiskAnalysisContext:
    if db.get(Investigation, investigation_id) is None:
        raise RiskAnalysisPrerequisiteError("Investigation not found.")

    extraction_run = db.scalar(
        select(ExtractionRun).where(ExtractionRun.investigation_id == investigation_id)
        .order_by(ExtractionRun.created_at.desc()).limit(1)
    )
    if extraction_run is None:
        raise RiskAnalysisPrerequisiteError("Run opportunity extraction first.")
    try:
        extraction = ExtractionResult.model_validate(extraction_run.result_json)
    except Exception:
        raise RiskAnalysisDataError("The latest extraction is invalid. Run extraction again.") from None

    submission = db.get(Submission, extraction_run.submission_id)
    if submission is None or submission.investigation_id != investigation_id:
        raise RiskAnalysisDataError("The latest extraction does not reference a submission for this investigation.")

    research_run = db.scalar(
        select(ResearchRun).where(
            ResearchRun.investigation_id == investigation_id,
            ResearchRun.extraction_run_id == extraction_run.id,
        ).order_by(ResearchRun.created_at.desc()).limit(1)
    )
    if research_run is None:
        raise RiskAnalysisPrerequisiteError("Run public research for the latest extraction first.")
    try:
        research = ResearchReport.model_validate(research_run.report_json)
    except Exception:
        raise RiskAnalysisDataError("The latest research report is invalid. Run public research again.") from None
    if research.id != research_run.id or research.investigation_id != investigation_id:
        raise RiskAnalysisDataError("The latest research report does not match this investigation.")

    verification_run = db.scalar(
        select(VerificationRun).where(
            VerificationRun.investigation_id == investigation_id,
            VerificationRun.research_run_id == research_run.id,
        ).order_by(VerificationRun.created_at.desc()).limit(1)
    )
    if verification_run is None:
        raise RiskAnalysisPrerequisiteError("Run claim verification for the latest research report first.")
    try:
        verification = VerificationReport.model_validate(verification_run.report_json)
    except Exception:
        raise RiskAnalysisDataError("The latest claim verification is invalid. Run claim verification again.") from None
    if (
        verification.id != verification_run.id
        or verification.investigation_id != investigation_id
        or verification.research_report_id != research_run.id
    ):
        raise RiskAnalysisDataError("The latest claim-verification report does not match these saved inputs.")

    evidence_records = db.scalars(
        select(ResearchEvidence).where(ResearchEvidence.research_run_id == research_run.id)
    ).all()
    evidence_by_id = {item.id: item for item in evidence_records}
    report_evidence = {item.id: item for item in research.evidence_items}
    if set(evidence_by_id) != set(report_evidence):
        raise RiskAnalysisDataError("Saved research evidence does not match its report snapshot.")
    report_sources = {item.id: item for item in research.sources}
    source_ids = set(report_sources)
    source_records = db.scalars(select(ResearchSource).where(ResearchSource.id.in_(source_ids))).all() if source_ids else []
    source_by_id = {item.id: item for item in source_records}
    if set(source_by_id) != source_ids:
        raise RiskAnalysisDataError("A saved research report references a source that is no longer available.")
    if any(item.investigation_id != investigation_id for item in source_records):
        raise RiskAnalysisDataError("Research evidence references a source from another investigation.")
    for record in evidence_records:
        source = source_by_id.get(record.source_id)
        evidence_snapshot = report_evidence[record.id]
        if source is None or record.source_id not in report_sources:
            raise RiskAnalysisDataError("A saved evidence item is missing its source in this research report.")
        if (
            evidence_snapshot.source_id != record.source_id
            or evidence_snapshot.excerpt != record.excerpt
            or evidence_snapshot.related_claim_ids != (record.related_claim_ids or [])
        ):
            raise RiskAnalysisDataError("Saved research evidence does not match its report snapshot.")
    for source in research.sources:
        if source.investigation_id not in {None, investigation_id}:
            raise RiskAnalysisDataError("The research report includes a source from another investigation.")

    claim_ids = {item.claim_id for item in extraction.important_claims}
    assessment_ids = [item.claim_id for item in verification.assessments]
    if len(assessment_ids) != len(set(assessment_ids)) or set(assessment_ids) != claim_ids:
        raise RiskAnalysisDataError("The saved verification does not assess each claim in the latest extraction exactly once.")
    saved_evidence_ids = set(evidence_by_id)
    for assessment in verification.assessments:
        cited = (
            assessment.supporting_evidence_ids + assessment.contradicting_evidence_ids
            + assessment.partially_relevant_evidence_ids
        )
        if not set(cited) <= saved_evidence_ids:
            raise RiskAnalysisDataError("The saved verification references evidence outside the latest research run.")

    return RiskAnalysisContext(
        investigation_id=investigation_id,
        extraction_run_id=extraction_run.id,
        research_run_id=research_run.id,
        verification_run_id=verification_run.id,
        submission_id=submission.id,
        submission_text=submission.text_content or "",
        extraction=extraction,
        research=research,
        verification=verification,
    )


def run_risk_analysis(context: RiskAnalysisContext, agent: Agent | None = None) -> RiskAnalysisReport:
    analyst = agent or build_risk_analysis_agent()
    return analyst.analyze(context)
