"""Request and response contracts for the coding API."""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=1, max_length=200)


class AnalyzeRequest(BaseModel):
    narrative: str = Field(min_length=1, max_length=8000)
    release: str | None = Field(default=None, max_length=16)
    limit: int = Field(default=8, ge=1, le=25)

    @field_validator("narrative")
    @classmethod
    def strip_narrative(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("narrative is required")
        return text


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=300)
    release: str | None = None
    levels: list[str] | None = None
    limit: int = Field(default=20, ge=1, le=50)
    include_non_current: bool = False


class ValidateRequest(BaseModel):
    code: str = Field(min_length=8, max_length=8)
    release: str | None = None
    narrative: str | None = Field(default=None, max_length=8000)

    @field_validator("code")
    @classmethod
    def digits(cls, value: str) -> str:
        if not value.isdigit():
            raise ValueError("code must be an 8-digit MedDRA code")
        return value


class ReviewRequest(BaseModel):
    session_id: str = Field(min_length=8, max_length=64)
    action: Literal["approve", "reject", "select_alternative", "correct"]
    candidate_id: str | None = None
    selected_code: str | None = None
    correction_code: str | None = None
    notes: str | None = Field(default=None, max_length=4000)


class HierarchyQuery(BaseModel):
    release: str | None = None
    limit: int = Field(default=200, ge=1, le=500)
    offset: int = Field(default=0, ge=0)


class HealthResponse(BaseModel):
    status: str
    release: dict[str, Any] | None = None
    embedding_provider: str
    llm_provider: str
