from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SourceDocument(BaseModel):
    filename: str | None = None
    text: str
    page_count: int | None = None


class IssueCandidate(BaseModel):
    issue_id: str
    source_ref: str | None = None
    raw_text: str


class NormalizedIssue(BaseModel):
    issue_id: str
    source_ref: str | None = None
    raw_text: str
    short_name: str
    reason: str
    description: str
    keywords: list[str] = Field(default_factory=list)
    cluster_id: str | None = None


class ClusterSummary(BaseModel):
    cluster_id: str
    title: str
    description: str
    keywords: list[str] = Field(default_factory=list)
    issue_ids: list[str] = Field(default_factory=list)
    examples: list[str] = Field(default_factory=list)


class ClusterDecision(BaseModel):
    action: Literal["assign", "create"]
    cluster_id: str | None = None
    title: str | None = None
    description: str | None = None
    keywords: list[str] = Field(default_factory=list)
    rationale: str | None = None


class AnalyzeRequest(BaseModel):
    text: str = ""
    filename: str | None = None
    batch_size: int = 12
    max_issue_chars: int = 1800
    emit_markdown: bool = True


class AnalyzeResponse(BaseModel):
    filename: str | None = None
    issue_count: int
    cluster_count: int
    clusters: list[ClusterSummary]
    issues: list[NormalizedIssue]
    warnings: list[str] = Field(default_factory=list)
    markdown: str | None = None
