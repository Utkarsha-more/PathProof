from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class InvestigationCreate(BaseModel):
    text: str | None = Field(default=None, max_length=100_000)
    url: str | None = Field(default=None, max_length=2_048)
    input_type: Literal["text", "url", "pdf"] | None = None

    @model_validator(mode="after")
    def require_one_input(self):
        has_text = bool(self.text and self.text.strip())
        has_url = bool(self.url and self.url.strip())
        if self.input_type == "pdf":
            if has_text or has_url:
                raise ValueError("PDF investigations are created before the PDF is uploaded.")
            return self
        if has_text == has_url:
            raise ValueError("Provide either non-empty text or one public URL.")
        if self.input_type == "text" and not has_text:
            raise ValueError("Text input requires non-empty text.")
        if self.input_type == "url" and not has_url:
            raise ValueError("URL input requires a URL.")
        return self


class SubmissionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    text_content: str | None
    source_url: str | None
    uploaded_filename: str | None
    file_hash: str | None
    created_at: datetime


class InvestigationRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    status: str
    input_type: str
    created_at: datetime
    updated_at: datetime


class InvestigationDetail(InvestigationRead):
    submissions: list[SubmissionRead]


class InvestigationList(BaseModel):
    items: list[InvestigationRead]
    total: int


class UploadRead(BaseModel):
    investigation_id: str
    submission_id: str
    status: Literal["submitted"]
    extracted_text_length: int
