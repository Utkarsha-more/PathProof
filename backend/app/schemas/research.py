from datetime import datetime, timezone
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class ResearchStatus(StrEnum):
    COMPLETED = "completed"
    PARTIAL = "partial"
    INSUFFICIENT_INFORMATION = "insufficient_information"


class ResearchSourceType(StrEnum):
    NEWS = "news"
    SOCIAL_PROFILE = "social_profile"
    JOB_BOARD = "job_board"
    OTHER = "other"
    UNKNOWN = "unknown"


class SourceProcessingStatus(StrEnum):
    RETRIEVED = "retrieved"
    PARTIAL = "partial"


class ResearchQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=200)
    related_claim_ids: list[str] = Field(default_factory=list)


class SearchSource(BaseModel):
    """Application-owned, normalized Tavily search result with provenance."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: str(uuid4()))
    investigation_id: str | None = None
    title: str = Field(min_length=1, max_length=500)
    original_url: str = Field(min_length=1, max_length=2048)
    normalized_url: str = Field(min_length=1, max_length=2048)
    domain: str = Field(min_length=1, max_length=253)
    source_type: ResearchSourceType = ResearchSourceType.UNKNOWN
    search_query: str = Field(min_length=1, max_length=200)
    discovered_by_queries: list[str] = Field(default_factory=list)
    content_excerpt: str = Field(default="", max_length=5000)
    retrieved_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    publication_date: str | None = Field(default=None, max_length=100)
    relevance_score: float | None = Field(default=None, ge=0, le=1)
    processing_status: SourceProcessingStatus = SourceProcessingStatus.RETRIEVED


class EvidenceItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: str(uuid4()))
    source_id: str
    excerpt: str = Field(min_length=1, max_length=5000)
    related_claim_ids: list[str] = Field(default_factory=list)
    evidence_context: str = Field(min_length=1, max_length=500)
    retrieved_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ResearchProcessingMetadata(BaseModel):
    provider: str = "tavily"
    processed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    duration_ms: int = Field(ge=0)
    queries_attempted: int = Field(ge=0)
    results_seen: int = Field(ge=0)


class ResearchReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: str(uuid4()))
    investigation_id: str
    status: ResearchStatus
    organization_researched: str | None = None
    opportunity_researched: str | None = None
    queries_executed: list[str] = Field(default_factory=list)
    sources: list[SearchSource] = Field(default_factory=list)
    evidence_items: list[EvidenceItem] = Field(default_factory=list)
    coverage_summary: str = Field(min_length=1)
    information_not_found: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    processing_metadata: ResearchProcessingMetadata
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ResearchStatusRead(BaseModel):
    report: ResearchReport | None


class ResearchStartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    refresh: bool = False


class ResearchSourcesRead(BaseModel):
    items: list[SearchSource]
    total: int


class ResearchEvidenceRead(BaseModel):
    items: list[EvidenceItem]
    total: int
