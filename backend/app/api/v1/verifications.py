import logging

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.claim_verifier import InvalidVerificationResponse
from app.db.session import get_db
from app.models import ClaimAssessmentRecord, VerificationRun
from app.providers.gemini import GeminiNotConfigured, GeminiProviderError, GeminiQuotaExceeded, GeminiUnavailable
from app.schemas.verification import VerificationHistoryRead, VerificationReport, VerificationStatusRead
from app.services.verification import (
    VerificationDataError,
    VerificationPrerequisiteError,
    build_verification_input,
    run_verification,
)

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/investigations/{investigation_id}/verify", response_model=VerificationReport, status_code=status.HTTP_201_CREATED)
def verify_claims(investigation_id: str, db: Session = Depends(get_db)):
    try:
        payload, research_run = build_verification_input(db, investigation_id)
    except VerificationPrerequisiteError as exc:
        code = 404 if str(exc) == "Investigation not found." else 409
        raise HTTPException(status_code=code, detail=str(exc)) from None
    except VerificationDataError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    try:
        report = run_verification(payload)
    except GeminiNotConfigured as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None
    except GeminiQuotaExceeded:
        raise HTTPException(
            status_code=503,
            detail="The configured AI provider reached a rate limit or quota during claim verification. Check provider quota, then retry. No verification result was saved.",
        ) from None
    except GeminiUnavailable:
        raise HTTPException(
            status_code=503,
            detail="The configured AI providers are temporarily unavailable for claim verification. Please retry later. No verification result was saved.",
        ) from None
    except GeminiProviderError as exc:
        raise HTTPException(status_code=502, detail="The configured AI providers could not complete claim verification. No verification result was saved.") from None
    except InvalidVerificationResponse as exc:
        messages = {
            "claim_coverage": "The AI response did not assess each saved claim exactly once.",
            "claim_mismatch": "The AI response returned claim text that did not match the saved extraction.",
            "evidence_reference": "The AI response cited evidence that was not supplied for that claim.",
            "output_schema": "The AI response did not match the required verification format.",
        }
        logger.warning("Claim verification output failed validation (%s)", exc.reason_code)
        raise HTTPException(
            status_code=502,
            detail=f"{messages.get(exc.reason_code, messages['output_schema'])} No result was saved. Please wait before retrying.",
        ) from None
    except Exception as exc:
        # Keep raw model output and internal exceptions out of API responses.
        logger.warning("Claim verification failed with %s", type(exc).__name__)
        raise HTTPException(status_code=502, detail="Claim verification could not be completed. No result was saved.") from None

    run = VerificationRun(
        id=report.id,
        investigation_id=investigation_id,
        research_run_id=research_run.id,
        report_json=report.model_dump(mode="json"),
        created_at=report.created_at,
    )
    try:
        db.add(run)
        db.flush()
        for assessment in report.assessments:
            db.add(ClaimAssessmentRecord(
                verification_run_id=report.id,
                claim_id=assessment.claim_id,
                status=assessment.status.value,
                explanation=assessment.explanation,
                supporting_evidence_ids=assessment.supporting_evidence_ids,
                contradicting_evidence_ids=assessment.contradicting_evidence_ids,
                partially_relevant_evidence_ids=assessment.partially_relevant_evidence_ids,
                unresolved_questions=assessment.unresolved_questions,
                limitations=assessment.limitations,
                created_at=report.created_at,
            ))
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.warning("Verification results could not be saved (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Verification results could not be saved.") from None
    return report


@router.get("/investigations/{investigation_id}/verification", response_model=VerificationStatusRead)
def get_verification(investigation_id: str, db: Session = Depends(get_db)):
    _ensure_investigation_exists(investigation_id, db)
    run = db.scalar(select(VerificationRun).where(VerificationRun.investigation_id == investigation_id)
                     .order_by(VerificationRun.created_at.desc()).limit(1))
    return VerificationStatusRead(report=VerificationReport.model_validate(run.report_json) if run else None)


@router.get("/investigations/{investigation_id}/verifications", response_model=VerificationHistoryRead)
def get_verification_history(investigation_id: str, db: Session = Depends(get_db)):
    _ensure_investigation_exists(investigation_id, db)
    runs = db.scalars(select(VerificationRun).where(VerificationRun.investigation_id == investigation_id)
                      .order_by(VerificationRun.created_at.desc())).all()
    return VerificationHistoryRead(items=[VerificationReport.model_validate(run.report_json) for run in runs], total=len(runs))


def _ensure_investigation_exists(investigation_id: str, db: Session) -> None:
    from app.models import Investigation

    if not db.get(Investigation, investigation_id):
        raise HTTPException(status_code=404, detail="Investigation not found.")
