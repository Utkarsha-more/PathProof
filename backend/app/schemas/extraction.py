from datetime import datetime, timezone
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


class OpportunityCategory(StrEnum):
    INTERNSHIP = "internship"
    JOB = "job"
    TRAINING_PROGRAM = "training_program"
    SCHOLARSHIP = "scholarship"
    FELLOWSHIP = "fellowship"
    OTHER = "other"


class ClaimCategory(StrEnum):
    ORGANIZATION = "organization"
    OPPORTUNITY_DETAILS = "opportunity_details"
    DURATION = "duration"
    DATES = "dates"
    COMPENSATION = "compensation"
    FEES = "fees"
    ELIGIBILITY = "eligibility"
    SKILLS = "skills"
    SELECTION = "selection"
    LOCATION = "location"
    CONTACT = "contact"
    OTHER = "other"


class ClaimAssertionType(StrEnum):
    EXPLICIT = "explicit"
    INFERRED = "inferred"


class ExtractedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(default_factory=lambda: str(uuid4()), description="Unique identifier for this claim.")
    claim_text: str = Field(min_length=1, description="One factual statement from the submitted opportunity material.")
    claim_category: ClaimCategory = Field(description="The subject area of the factual statement.")
    source_context: str = Field(min_length=1, description="Verbatim source wording that supports the claim or its interpretation.")
    assertion_type: ClaimAssertionType = Field(description="Whether the statement is explicit in the source or inferred from it.")


class ExtractorOutput(BaseModel):
    """Structured facts stated or reasonably inferred from submitted opportunity material."""

    model_config = ConfigDict(extra="forbid")

    organization_name: str | None = Field(default=None, description="Organization named in the source; null if not stated.")
    opportunity_title: str | None = Field(default=None, description="Title of the opportunity; null if not stated.")
    opportunity_category: OpportunityCategory = Field(description="Best fitting category; use other when unclear.")
    description: str | None = Field(default=None, description="Concise description preserving the source's meaning; null if unavailable.")
    duration: str | None = Field(default=None, description="Stated opportunity duration; null if not stated.")
    start_date: str | None = Field(default=None, description="Stated start date or period; null if not stated.")
    application_deadline: str | None = Field(default=None, description="Stated application deadline; null if not stated.")
    stipend_or_salary: str | None = Field(default=None, description="Stated compensation; null if not stated.")
    fees_or_payment_requirements: str | None = Field(default=None, description="Stated fees, deposits, or other payment requirements; null if not stated.")
    eligibility_criteria: list[str] | None = Field(default=None, description="Eligibility conditions stated in the source; null if none are stated.")
    required_skills: list[str] | None = Field(default=None, description="Skills or qualifications explicitly requested; null if none are stated.")
    selection_process: list[str] | None = Field(default=None, description="Selection steps stated in the source; null if not stated.")
    location: str | None = Field(default=None, description="Stated city, region, or geographic scope; null if not stated.")
    work_mode: str | None = Field(default=None, description="Stated remote, hybrid, or on-site mode; null if not stated.")
    contact_information: list[str] | None = Field(default=None, description="Contact details present in the source; null if none are stated.")
    important_claims: list[ExtractedClaim] = Field(default_factory=list, description="Factual claims from the source that future agents can verify.")
    missing_or_ambiguous_information: list[str] = Field(default_factory=list, description="Important fields that are absent or unclear in the source.")
    extraction_warnings: list[str] = Field(default_factory=list, description="Caveats about ambiguity, conflicting wording, or extraction quality.")

    @model_validator(mode="after")
    def claim_ids_are_unique(self):
        claim_ids = [claim.claim_id for claim in self.important_claims]
        if len(claim_ids) != len(set(claim_ids)):
            raise ValueError("Claim IDs must be unique.")
        return self


class ProcessingMetadata(BaseModel):
    provider: str = "google-gemini"
    model: str
    processed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    source_type: str
    input_characters: int = Field(ge=0)
    duration_ms: int = Field(ge=0)
    attempts: int = Field(ge=1)


class ExtractionResult(ExtractorOutput):
    processing_metadata: ProcessingMetadata


class ExtractionRecordRead(BaseModel):
    id: str
    investigation_id: str
    submission_id: str
    created_at: datetime
    result: ExtractionResult


class ExtractionStatusRead(BaseModel):
    extraction: ExtractionRecordRead | None
