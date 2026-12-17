from datetime import datetime, timezone
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.extraction import ExtractionResult
from app.schemas.research import ResearchReport
from app.schemas.verification import VerificationReport


class RiskCategory(StrEnum):
    FINANCIAL_TRANSPARENCY = "financial_transparency"
    ORGANIZATION_IDENTITY = "organization_identity_public_presence"
    OPPORTUNITY_TRANSPARENCY = "opportunity_transparency"
    CLAIM_EVIDENCE_INCONSISTENCY = "claim_evidence_inconsistency"
    COMMUNICATION_RECRUITMENT = "communication_recruitment"


class RiskFindingType(StrEnum):
    EVIDENCE_BACKED_CONCERN = "evidence_backed_concern"
    MISSING_INFORMATION_GAP = "missing_information_gap"
    CONTEXTUAL_OBSERVATION = "contextual_observation"


class RiskSeverity(StrEnum):
    INFORMATIONAL = "INFORMATIONAL"
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class RiskRunStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class RiskFindingDraft(BaseModel):
    """Model output without application-generated identifiers."""

    model_config = ConfigDict(extra="forbid")

    finding_type: RiskFindingType
    category: RiskCategory
    title: str = Field(min_length=3, max_length=160)
    description: str = Field(min_length=1, max_length=1600)
    severity: RiskSeverity
    severity_rationale: str = Field(min_length=1, max_length=1000)
    evidence_basis: str = Field(min_length=1, max_length=1000)
    explanation: str = Field(min_length=1, max_length=2000)
    potential_impact: str = Field(min_length=1, max_length=1000)
    recommended_action: str = Field(min_length=1, max_length=1000)
    certainty_explanation: str = Field(min_length=1, max_length=1000)
    related_claim_ids: list[str] = Field(default_factory=list)
    related_evidence_ids: list[str] = Field(default_factory=list)
    related_source_ids: list[str] = Field(default_factory=list)
    related_submission_ids: list[str] = Field(default_factory=list)
    related_run_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def references_are_unique_and_findings_are_cited(self):
        for field_name in (
            "related_claim_ids", "related_evidence_ids", "related_source_ids",
            "related_submission_ids", "related_run_ids",
        ):
            values = getattr(self, field_name)
            if len(values) != len(set(values)):
                raise ValueError(f"{field_name} must not contain duplicate IDs.")
        all_refs = (
            self.related_claim_ids + self.related_evidence_ids + self.related_source_ids
            + self.related_submission_ids + self.related_run_ids
        )
        if not all_refs:
            raise ValueError("Every risk finding must reference saved investigation data.")
        return self


class RiskAnalysisAgentOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    findings: list[RiskFindingDraft] = Field(default_factory=list, max_length=30)


class RiskFinding(RiskFindingDraft):
    finding_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1, max_length=36)


class RiskAnalysisProcessingMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str
    processed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    duration_ms: int = Field(ge=0)
    attempts: int = Field(ge=1)
    deterministic_findings: int = Field(ge=0)


class RiskAnalysisReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: str(uuid4()))
    investigation_id: str
    extraction_run_id: str
    research_run_id: str
    verification_run_id: str
    findings: list[RiskFinding]
    total_findings: int = Field(ge=0)
    evidence_backed_concern_count: int = Field(ge=0)
    missing_information_gap_count: int = Field(ge=0)
    contextual_observation_count: int = Field(ge=0)
    limitations: list[str] = Field(default_factory=list)
    processing_metadata: RiskAnalysisProcessingMetadata
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def counts_match_findings(self):
        expected = {
            "total_findings": len(self.findings),
            "evidence_backed_concern_count": sum(x.finding_type == RiskFindingType.EVIDENCE_BACKED_CONCERN for x in self.findings),
            "missing_information_gap_count": sum(x.finding_type == RiskFindingType.MISSING_INFORMATION_GAP for x in self.findings),
            "contextual_observation_count": sum(x.finding_type == RiskFindingType.CONTEXTUAL_OBSERVATION for x in self.findings),
        }
        for field_name, count in expected.items():
            if getattr(self, field_name) != count:
                raise ValueError(f"{field_name} does not match findings.")
        ids = [finding.finding_id for finding in self.findings]
        if len(ids) != len(set(ids)):
            raise ValueError("Finding IDs must be unique within a report.")
        return self


class RiskAnalysisContext(BaseModel):
    """Only the latest persisted results for one investigation."""

    model_config = ConfigDict(extra="forbid")

    investigation_id: str
    extraction_run_id: str
    research_run_id: str
    verification_run_id: str
    submission_id: str
    submission_text: str = ""
    extraction: ExtractionResult
    research: ResearchReport
    verification: VerificationReport


class RiskAnalysisRunRead(BaseModel):
    id: str
    investigation_id: str
    extraction_run_id: str
    research_run_id: str
    verification_run_id: str
    status: RiskRunStatus
    report: RiskAnalysisReport | None
    failure_message: str | None = None
    created_at: datetime
    completed_at: datetime | None


class RiskAnalysisStatusRead(BaseModel):
    latest_run: RiskAnalysisRunRead | None
    missing_prerequisites: list[str] = Field(default_factory=list)


class RiskAnalysisHistoryRead(BaseModel):
    items: list[RiskAnalysisRunRead]
    total: int
