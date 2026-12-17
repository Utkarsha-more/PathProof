from datetime import datetime, timezone
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.extraction import ClaimCategory


class VerificationStatus(StrEnum):
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    UNVERIFIED = "UNVERIFIED"


class VerificationClaimInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim_id: str = Field(min_length=1, max_length=36)
    claim_category: ClaimCategory
    claim_text: str = Field(min_length=1)
    source_context: str = Field(min_length=1)


class VerificationEvidenceInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    evidence_id: str = Field(min_length=1, max_length=36)
    source_id: str = Field(min_length=1, max_length=36)
    source_title: str = Field(min_length=1, max_length=500)
    source_domain: str = Field(min_length=1, max_length=253)
    source_url: str = Field(min_length=1, max_length=2048)
    source_type: str = Field(default="unknown", min_length=1, max_length=40)
    search_query: str = Field(default="unknown", min_length=1, max_length=200)
    source_relevance_score: float | None = Field(default=None, ge=0, le=1)
    publication_date: str | None = Field(default=None, max_length=100)
    source_retrieved_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    excerpt: str = Field(min_length=1, max_length=5000)
    related_claim_ids: list[str] = Field(default_factory=list)
    eligible_claim_ids: list[str] = Field(default_factory=list)
    evidence_context: str = Field(min_length=1, max_length=500)
    evidence_retrieved_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class VerificationInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    investigation_id: str = Field(min_length=1, max_length=36)
    research_report_id: str = Field(min_length=1, max_length=36)
    claims: list[VerificationClaimInput]
    evidence: list[VerificationEvidenceInput]

    @model_validator(mode="after")
    def unique_ids(self):
        claim_ids = [claim.claim_id for claim in self.claims]
        evidence_ids = [item.evidence_id for item in self.evidence]
        if len(claim_ids) != len(set(claim_ids)):
            raise ValueError("Claim IDs must be unique.")
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("Evidence IDs must be unique.")
        return self


class ClaimAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim_id: str
    claim_text: str
    status: VerificationStatus
    explanation: str = Field(min_length=1, max_length=4000)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    contradicting_evidence_ids: list[str] = Field(default_factory=list)
    partially_relevant_evidence_ids: list[str] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def evidence_lists_disjoint(self):
        groups = [self.supporting_evidence_ids, self.contradicting_evidence_ids, self.partially_relevant_evidence_ids]
        flattened = [item for group in groups for item in group]
        if len(flattened) != len(set(flattened)):
            raise ValueError("An evidence item may appear in only one assessment evidence category.")
        return self


class VerificationAgentOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    assessments: list[ClaimAssessment]


class VerificationProcessingMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider: str
    model: str
    processed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    duration_ms: int = Field(ge=0)
    attempts: int = Field(ge=1)


class VerificationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(default_factory=lambda: str(uuid4()))
    investigation_id: str
    research_report_id: str
    assessments: list[ClaimAssessment]
    total_claims_assessed: int = Field(ge=0)
    supported_count: int = Field(ge=0)
    contradicted_count: int = Field(ge=0)
    partially_supported_count: int = Field(ge=0)
    unverified_count: int = Field(ge=0)
    coverage_summary: str = Field(min_length=1)
    limitations: list[str] = Field(default_factory=list)
    processing_metadata: VerificationProcessingMetadata
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def counts_match_assessments(self):
        expected = {
            "total_claims_assessed": len(self.assessments),
            "supported_count": sum(x.status == VerificationStatus.SUPPORTED for x in self.assessments),
            "contradicted_count": sum(x.status == VerificationStatus.CONTRADICTED for x in self.assessments),
            "partially_supported_count": sum(x.status == VerificationStatus.PARTIALLY_SUPPORTED for x in self.assessments),
            "unverified_count": sum(x.status == VerificationStatus.UNVERIFIED for x in self.assessments),
        }
        for key, value in expected.items():
            if getattr(self, key) != value:
                raise ValueError(f"{key} does not match assessments.")
        return self


class VerificationStatusRead(BaseModel):
    report: VerificationReport | None


class VerificationHistoryRead(BaseModel):
    items: list[VerificationReport]
    total: int
