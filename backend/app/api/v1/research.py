from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.core.config import get_settings
from app.db.session import get_db
from app.models import ExtractionRun, Investigation, ResearchEvidence, ResearchRun, ResearchSource
from app.providers.tavily import TavilyNotConfigured, TavilyProviderError, TavilyRateLimited
from app.schemas.extraction import ExtractionResult
from app.schemas.research import (
    EvidenceItem,
    ResearchEvidenceRead,
    ResearchReport,
    ResearchSourceType,
    ResearchSourcesRead,
    ResearchStartRequest,
    ResearchStatusRead,
    SearchSource,
    SourceProcessingStatus,
)
from app.services.research import build_researcher_agent

router = APIRouter()


def _source_read(record: ResearchSource) -> SearchSource:
    return SearchSource(
        id=record.id,
        investigation_id=record.investigation_id,
        title=record.title,
        original_url=record.original_url,
        normalized_url=record.normalized_url,
        domain=record.domain,
        source_type=ResearchSourceType(record.source_type),
        search_query=record.search_query,
        discovered_by_queries=record.discovered_by_queries or [],
        content_excerpt=record.content_excerpt,
        retrieved_at=record.retrieved_at,
        publication_date=record.publication_date,
        relevance_score=record.relevance_score,
        processing_status=SourceProcessingStatus(record.processing_status),
    )


def _evidence_read(record: ResearchEvidence) -> EvidenceItem:
    return EvidenceItem(
        id=record.id,
        source_id=record.source_id,
        excerpt=record.excerpt,
        related_claim_ids=record.related_claim_ids or [],
        evidence_context=record.evidence_context,
        retrieved_at=record.retrieved_at,
    )


@router.post(
    "/investigations/{investigation_id}/research",
    response_model=ResearchReport,
    status_code=status.HTTP_201_CREATED,
)
def start_research(
    investigation_id: str,
    db: Session = Depends(get_db),
    payload: ResearchStartRequest | None = None,
):
    investigation = db.scalar(
        select(Investigation)
        .options(selectinload(Investigation.submissions))
        .where(Investigation.id == investigation_id)
    )
    if not investigation:
        raise HTTPException(status_code=404, detail="Investigation not found.")

    extraction_run = db.scalar(
        select(ExtractionRun)
        .where(ExtractionRun.investigation_id == investigation_id)
        .order_by(ExtractionRun.created_at.desc())
        .limit(1)
    )
    if not extraction_run:
        raise HTTPException(status_code=409, detail="Run opportunity extraction before starting public research.")
    if not payload or not payload.refresh:
        previous_run = db.scalar(
            select(ResearchRun)
            .where(ResearchRun.investigation_id == investigation_id, ResearchRun.extraction_run_id == extraction_run.id)
            .order_by(ResearchRun.created_at.desc())
            .limit(1)
        )
        if previous_run:
            return ResearchReport.model_validate(previous_run.report_json)
    try:
        extraction = ExtractionResult.model_validate(extraction_run.result_json)
    except Exception:
        raise HTTPException(status_code=409, detail="The saved extraction is invalid. Run extraction again before research.") from None

    submitted_url = next((item.source_url for item in reversed(investigation.submissions) if item.source_url), None)
    agent = build_researcher_agent(get_settings())
    try:
        report = agent.research(investigation_id, extraction, submitted_url=submitted_url)
    except TavilyNotConfigured as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None
    except TavilyRateLimited as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None
    except TavilyProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from None

    run = ResearchRun(
        id=report.id,
        investigation_id=investigation_id,
        extraction_run_id=extraction_run.id,
        status=report.status.value,
        report_json={},
        created_at=report.created_at,
    )
    db.add(run)
    try:
        db.flush()
        persisted_sources: list[SearchSource] = []
        source_id_by_agent_id: dict[str, str] = {}
        for source in report.sources:
            record = db.scalar(
                select(ResearchSource).where(
                    ResearchSource.investigation_id == investigation_id,
                    ResearchSource.normalized_url == source.normalized_url,
                )
            )
            if record:
                queries = list(dict.fromkeys((record.discovered_by_queries or []) + source.discovered_by_queries + [source.search_query]))[:100]
                if len(source.content_excerpt) > len(record.content_excerpt):
                    record.content_excerpt = source.content_excerpt
                record.discovered_by_queries = queries
            else:
                record = ResearchSource(
                    id=source.id,
                    investigation_id=investigation_id,
                    normalized_url=source.normalized_url,
                    title=source.title,
                    original_url=source.original_url,
                    domain=source.domain,
                    source_type=source.source_type.value,
                    search_query=source.search_query,
                    discovered_by_queries=list(dict.fromkeys(source.discovered_by_queries + [source.search_query]))[:100],
                    content_excerpt=source.content_excerpt,
                    retrieved_at=source.retrieved_at,
                    publication_date=source.publication_date,
                    relevance_score=source.relevance_score,
                    processing_status=source.processing_status.value,
                )
                db.add(record)
                db.flush()
            source_id_by_agent_id[source.id] = record.id
            persisted_sources.append(source.model_copy(update={"id": record.id, "investigation_id": investigation_id}))

        persisted_evidence: list[EvidenceItem] = []
        for evidence in report.evidence_items:
            source_id = source_id_by_agent_id.get(evidence.source_id, evidence.source_id)
            persisted = evidence.model_copy(update={"source_id": source_id})
            persisted_evidence.append(persisted)
            db.add(ResearchEvidence(
                id=persisted.id,
                research_run_id=report.id,
                source_id=source_id,
                excerpt=persisted.excerpt,
                related_claim_ids=persisted.related_claim_ids,
                evidence_context=persisted.evidence_context,
                retrieved_at=persisted.retrieved_at,
            ))

        report = report.model_copy(update={"sources": persisted_sources, "evidence_items": persisted_evidence})
        run.report_json = report.model_dump(mode="json")
        db.commit()
        return report
    except Exception:
        db.rollback()
        raise HTTPException(status_code=500, detail="Research results could not be saved.") from None


@router.get("/investigations/{investigation_id}/research", response_model=ResearchStatusRead)
def get_research(investigation_id: str, db: Session = Depends(get_db)):
    if not db.get(Investigation, investigation_id):
        raise HTTPException(status_code=404, detail="Investigation not found.")
    run = db.scalar(
        select(ResearchRun)
        .where(ResearchRun.investigation_id == investigation_id)
        .order_by(ResearchRun.created_at.desc())
        .limit(1)
    )
    return ResearchStatusRead(report=ResearchReport.model_validate(run.report_json) if run else None)


@router.get("/investigations/{investigation_id}/sources", response_model=ResearchSourcesRead)
def get_sources(investigation_id: str, db: Session = Depends(get_db)):
    if not db.get(Investigation, investigation_id):
        raise HTTPException(status_code=404, detail="Investigation not found.")
    records = db.scalars(
        select(ResearchSource)
        .where(ResearchSource.investigation_id == investigation_id)
        .order_by(ResearchSource.retrieved_at.desc())
    ).all()
    return ResearchSourcesRead(items=[_source_read(record) for record in records], total=len(records))


@router.get("/investigations/{investigation_id}/evidence", response_model=ResearchEvidenceRead)
def get_evidence(investigation_id: str, db: Session = Depends(get_db)):
    if not db.get(Investigation, investigation_id):
        raise HTTPException(status_code=404, detail="Investigation not found.")
    records = db.scalars(
        select(ResearchEvidence)
        .join(ResearchRun, ResearchRun.id == ResearchEvidence.research_run_id)
        .where(ResearchRun.investigation_id == investigation_id)
        .order_by(ResearchEvidence.retrieved_at.desc())
    ).all()
    return ResearchEvidenceRead(items=[_evidence_read(record) for record in records], total=len(records))
