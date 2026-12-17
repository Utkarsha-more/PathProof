from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.agents.extractor import InvalidExtractionResponse
from app.core.config import get_settings
from app.db.session import get_db
from app.models import ExtractionRun, Investigation, Submission
from app.providers.gemini import GeminiNotConfigured, GeminiProviderError, GeminiQuotaExceeded
from app.schemas.extraction import ExtractionRecordRead, ExtractionResult, ExtractionStatusRead
from app.services.extraction import build_extractor_agent

router = APIRouter()


def _read_record(record: ExtractionRun) -> ExtractionRecordRead:
    return ExtractionRecordRead(
        id=record.id,
        investigation_id=record.investigation_id,
        submission_id=record.submission_id,
        created_at=record.created_at,
        result=ExtractionResult.model_validate(record.result_json),
    )


@router.post("/investigations/{investigation_id}/extract", response_model=ExtractionRecordRead, status_code=status.HTTP_201_CREATED)
def extract_investigation(investigation_id: str, db: Session = Depends(get_db)):
    investigation = db.scalar(
        select(Investigation)
        .options(selectinload(Investigation.submissions))
        .where(Investigation.id == investigation_id)
    )
    if not investigation:
        raise HTTPException(status_code=404, detail="Investigation not found.")

    submission = db.scalar(
        select(Submission)
        .where(Submission.investigation_id == investigation.id, Submission.text_content.is_not(None), Submission.text_content != "")
        .order_by(Submission.created_at.desc())
        .limit(1)
    )
    if not submission or not submission.text_content or not submission.text_content.strip():
        if any(item.source_url for item in investigation.submissions):
            raise HTTPException(
                status_code=409,
                detail="Webpage content has not been retrieved. Paste the page text or upload its PDF before extraction.",
            )
        raise HTTPException(status_code=422, detail="This investigation has no readable submitted text to extract.")

    agent = build_extractor_agent(get_settings())
    try:
        result = agent.extract(submission.text_content, investigation.input_type)
    except GeminiNotConfigured as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None
    except GeminiQuotaExceeded as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None
    except GeminiProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from None
    except InvalidExtractionResponse as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None

    record = ExtractionRun(
        investigation_id=investigation.id,
        submission_id=submission.id,
        result_json=result.model_dump(mode="json"),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return _read_record(record)


@router.get("/investigations/{investigation_id}/extraction", response_model=ExtractionStatusRead)
def get_extraction(investigation_id: str, db: Session = Depends(get_db)):
    if not db.get(Investigation, investigation_id):
        raise HTTPException(status_code=404, detail="Investigation not found.")
    record = db.scalar(
        select(ExtractionRun)
        .where(ExtractionRun.investigation_id == investigation_id)
        .order_by(ExtractionRun.created_at.desc())
        .limit(1)
    )
    return ExtractionStatusRead(extraction=_read_record(record) if record else None)
