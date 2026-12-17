import hashlib
import logging
from pathlib import Path
from uuid import uuid4

import pymupdf as fitz
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.core.config import get_settings
from app.db.session import get_db
from app.models import Investigation, Submission
from app.schemas.investigation import InvestigationCreate, InvestigationDetail, InvestigationList, InvestigationRead, UploadRead
from app.services.url_validation import UnsafeURLError, validate_public_url

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/health")
def health():
    settings = get_settings()
    return {"status": "ok", "application": settings.app_name, "version": settings.app_version}


@router.post("/investigations", response_model=InvestigationRead, status_code=status.HTTP_201_CREATED)
def create_investigation(payload: InvestigationCreate, db: Session = Depends(get_db)):
    input_type = payload.input_type or ("text" if payload.text and payload.text.strip() else "url")
    submission = Submission(text_content=payload.text.strip() if payload.text and payload.text.strip() else None)
    if input_type == "url":
        try:
            submission.source_url = validate_public_url(payload.url or "")
        except UnsafeURLError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
    investigation = Investigation(input_type=input_type, submissions=[] if input_type == "pdf" else [submission])
    db.add(investigation)
    db.commit()
    db.refresh(investigation)
    return investigation


@router.post("/investigations/{investigation_id}/uploads", response_model=UploadRead, status_code=status.HTTP_201_CREATED)
def upload_pdf(investigation_id: str, file: UploadFile = File(...), db: Session = Depends(get_db)):
    investigation = db.get(Investigation, investigation_id)
    if not investigation:
        raise HTTPException(status_code=404, detail="Investigation not found.")
    settings = get_settings()
    filename = Path(file.filename or "upload.pdf").name
    if Path(filename).suffix.lower() != ".pdf" or file.content_type != "application/pdf":
        raise HTTPException(status_code=415, detail="Upload a PDF file with application/pdf content type.")
    limit = settings.max_upload_size_mb * 1024 * 1024
    content = file.file.read(limit + 1)
    if len(content) > limit:
        raise HTTPException(status_code=413, detail=f"PDF exceeds the {settings.max_upload_size_mb} MB upload limit.")
    if not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=415, detail="The uploaded file is not a valid PDF.")
    try:
        with fitz.open(stream=content, filetype="pdf") as document:
            extracted_text = "\n\n".join(page.get_text("text") for page in document).strip()
    except (fitz.FileDataError, RuntimeError, ValueError):
        raise HTTPException(status_code=422, detail="The PDF could not be read.") from None
    content_hash = hashlib.sha256(content).hexdigest()
    existing = db.scalar(
        select(Submission).where(Submission.investigation_id == investigation.id, Submission.file_hash == content_hash)
    )
    if existing:
        return UploadRead(
            investigation_id=investigation.id,
            submission_id=existing.id,
            status="submitted",
            extracted_text_length=len(existing.text_content or ""),
        )
    stored_name = f"{uuid4().hex}.pdf"
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    stored_path = upload_dir / stored_name
    stored_path.write_bytes(content)
    submission = Submission(
        investigation_id=investigation.id,
        text_content=extracted_text,
        uploaded_filename=filename[:255],
        file_hash=content_hash,
    )
    investigation.input_type = "pdf"
    db.add(submission)
    try:
        db.commit()
    except Exception:
        db.rollback()
        stored_path.unlink(missing_ok=True)
        raise
    db.refresh(submission)
    logger.info("PDF submission stored for investigation %s", investigation.id)
    return UploadRead(investigation_id=investigation.id, submission_id=submission.id, status="submitted", extracted_text_length=len(extracted_text))


@router.get("/investigations", response_model=InvestigationList)
def list_investigations(db: Session = Depends(get_db)):
    items = db.scalars(select(Investigation).order_by(Investigation.created_at.desc())).all()
    total = db.scalar(select(func.count()).select_from(Investigation)) or 0
    return InvestigationList(items=items, total=total)


@router.get("/investigations/{investigation_id}", response_model=InvestigationDetail)
def get_investigation(investigation_id: str, db: Session = Depends(get_db)):
    investigation = db.scalar(select(Investigation).options(selectinload(Investigation.submissions)).where(Investigation.id == investigation_id))
    if not investigation:
        raise HTTPException(status_code=404, detail="Investigation not found.")
    return investigation
