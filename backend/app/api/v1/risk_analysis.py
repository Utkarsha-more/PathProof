import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.risk_analyst import InvalidRiskAnalysisResponse
from app.db.session import get_db
from app.models import Investigation, RiskAnalysisRun, RiskFindingRecord
from app.providers.gemini import GeminiNotConfigured, GeminiProviderError, GeminiQuotaExceeded, GeminiUnavailable
from app.schemas.risk_analysis import (
    RiskAnalysisHistoryRead,
    RiskAnalysisReport,
    RiskAnalysisRunRead,
    RiskAnalysisStatusRead,
    RiskRunStatus,
)
from app.services.risk_analysis import (
    RiskAnalysisDataError,
    RiskAnalysisPrerequisiteError,
    build_risk_analysis_context,
    missing_risk_prerequisites,
    run_risk_analysis,
)

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post(
    "/investigations/{investigation_id}/risk-analysis",
    response_model=RiskAnalysisRunRead,
    status_code=status.HTTP_201_CREATED,
)
def create_risk_analysis(investigation_id: str, db: Session = Depends(get_db)):
    try:
        context = build_risk_analysis_context(db, investigation_id)
    except RiskAnalysisPrerequisiteError as exc:
        code = 404 if str(exc) == "Investigation not found." else 409
        raise HTTPException(status_code=code, detail=exc.missing) from None
    except RiskAnalysisDataError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None

    run = RiskAnalysisRun(
        investigation_id=investigation_id,
        extraction_run_id=context.extraction_run_id,
        research_run_id=context.research_run_id,
        verification_run_id=context.verification_run_id,
        status=RiskRunStatus.RUNNING.value,
    )
    db.add(run)
    try:
        db.commit()
        db.refresh(run)
    except Exception:
        db.rollback()
        raise HTTPException(status_code=500, detail="Risk analysis could not be started.") from None

    try:
        report = run_risk_analysis(context)
        if (
            report.investigation_id != investigation_id
            or report.extraction_run_id != context.extraction_run_id
            or report.research_run_id != context.research_run_id
            or report.verification_run_id != context.verification_run_id
        ):
            raise InvalidRiskAnalysisResponse("report_scope")
    except GeminiNotConfigured:
        return _mark_failed(db, run, "AI analysis is not configured. Set GEMINI_API_KEY in the backend environment.", 503)
    except GeminiQuotaExceeded:
        return _mark_failed(db, run, "The configured AI provider reached a rate limit or quota. Retry later. No completed analysis was saved.", 503)
    except GeminiUnavailable:
        return _mark_failed(db, run, "The configured AI provider is temporarily unavailable. Retry later. No completed analysis was saved.", 503)
    except GeminiProviderError:
        return _mark_failed(db, run, "The configured AI provider could not complete risk analysis. No completed analysis was saved.", 502)
    except InvalidRiskAnalysisResponse as exc:
        logger.warning("Risk analysis output failed validation (%s)", exc.reason_code)
        return _mark_failed(db, run, "The AI response did not meet the evidence and safety requirements. No completed analysis was saved.", 502)
    except Exception as exc:
        logger.warning("Risk analysis failed with %s", type(exc).__name__)
        return _mark_failed(db, run, "Risk analysis could not be completed. No completed analysis was saved.", 502)

    try:
        run.status = RiskRunStatus.COMPLETED.value
        run.report_json = report.model_dump(mode="json")
        run.completed_at = datetime.now(timezone.utc)
        run.failure_message = None
        for finding in report.findings:
            db.add(RiskFindingRecord(
                risk_analysis_run_id=run.id,
                finding_id=finding.finding_id,
                finding_type=finding.finding_type.value,
                category=finding.category.value,
                severity=finding.severity.value,
                finding_json=finding.model_dump(mode="json"),
                created_at=report.created_at,
            ))
        db.commit()
        db.refresh(run)
    except Exception as exc:
        db.rollback()
        logger.warning("Risk analysis result could not be saved (%s)", type(exc).__name__)
        return _mark_failed(db, run, "Risk analysis results could not be saved. No completed analysis was recorded.", 500)
    return _read_run(run)


@router.get("/investigations/{investigation_id}/risk-analysis", response_model=RiskAnalysisStatusRead)
def get_risk_analysis(investigation_id: str, db: Session = Depends(get_db)):
    _ensure_investigation_exists(investigation_id, db)
    run = db.scalar(
        select(RiskAnalysisRun).where(RiskAnalysisRun.investigation_id == investigation_id)
        .order_by(RiskAnalysisRun.created_at.desc()).limit(1)
    )
    return RiskAnalysisStatusRead(
        latest_run=_read_run(run) if run else None,
        missing_prerequisites=missing_risk_prerequisites(db, investigation_id),
    )


@router.get("/investigations/{investigation_id}/risk-analyses", response_model=RiskAnalysisHistoryRead)
def get_risk_analysis_history(investigation_id: str, db: Session = Depends(get_db)):
    _ensure_investigation_exists(investigation_id, db)
    runs = db.scalars(
        select(RiskAnalysisRun).where(RiskAnalysisRun.investigation_id == investigation_id)
        .order_by(RiskAnalysisRun.created_at.desc())
    ).all()
    return RiskAnalysisHistoryRead(items=[_read_run(run) for run in runs], total=len(runs))


def _mark_failed(db: Session, run: RiskAnalysisRun, message: str, code: int):
    run.status = RiskRunStatus.FAILED.value
    run.failure_message = message
    run.completed_at = datetime.now(timezone.utc)
    try:
        db.add(run)
        db.commit()
    except Exception:
        db.rollback()
    raise HTTPException(status_code=code, detail=message) from None


def _read_run(run: RiskAnalysisRun) -> RiskAnalysisRunRead:
    return RiskAnalysisRunRead(
        id=run.id,
        investigation_id=run.investigation_id,
        extraction_run_id=run.extraction_run_id,
        research_run_id=run.research_run_id,
        verification_run_id=run.verification_run_id,
        status=RiskRunStatus(run.status),
        report=RiskAnalysisReport.model_validate(run.report_json) if run.report_json else None,
        failure_message=run.failure_message,
        created_at=run.created_at,
        completed_at=run.completed_at,
    )


def _ensure_investigation_exists(investigation_id: str, db: Session) -> None:
    if not db.get(Investigation, investigation_id):
        raise HTTPException(status_code=404, detail="Investigation not found.")
