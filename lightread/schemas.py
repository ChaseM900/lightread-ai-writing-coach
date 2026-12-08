from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class ExamType(str, Enum):
    IELTS = "ielts"
    TOEFL = "toefl"
    GAOKAO = "gaokao"


class IssueCategory(str, Enum):
    GRAMMAR = "grammar"
    LEXICAL = "lexical"
    COHERENCE = "coherence"
    TASK = "task"
    MECHANICS = "mechanics"


class Severity(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class EvaluationRequest(BaseModel):
    learner_id: str = Field(..., min_length=1, max_length=64, description="Learner identifier for memory tracking")
    exam_type: ExamType = Field(default=ExamType.IELTS)
    prompt: str = Field(..., min_length=5, max_length=1000, description="Writing prompt / task question")
    essay: str = Field(..., min_length=1, max_length=12000, description="Student English essay")
    idempotency_key: Optional[str] = Field(default=None, max_length=128)
    ephemeral: bool = Field(
        default=False,
        description="If true, do not persist raw essay text to SQLite (privacy-first mode)",
    )


class DimensionScore(BaseModel):
    dimension: str
    score: float
    max_score: float
    rationale: str
    evidence_quotes: List[str] = Field(default_factory=list)


class SentenceIssue(BaseModel):
    sentence_index: int = Field(..., ge=0, description="0-based index into segmented sentences")
    original_quote: str = Field(..., min_length=1)
    category: IssueCategory
    severity: Severity
    explanation: str
    suggested_revision: Optional[str] = None


class TargetedDrill(BaseModel):
    focus_category: IssueCategory
    title: str
    instruction: str
    source_sentence: Optional[str] = None
    target_pattern: str
    example_model: str


class RawModelDiagnosis(BaseModel):
    """Structured contract expected from an LLM or local analyzer before deterministic gating."""

    dimensions: List[DimensionScore]
    reported_overall: Optional[float] = None
    sentence_issues: List[SentenceIssue] = Field(default_factory=list)
    strengths: List[str] = Field(default_factory=list)
    priority_next_step: str
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)


class ValidationReport(BaseModel):
    passed: bool
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    computed_overall: Optional[float] = None
    grounding_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    dropped_ungrounded_issues: int = 0


class StepTrace(BaseModel):
    step: str
    status: Literal["ok", "retried", "degraded", "blocked", "skipped"]
    duration_ms: float
    attempt: int = 1
    detail: Optional[str] = None


class MemoryReflection(BaseModel):
    prior_submissions: int
    recurring_weaknesses: List[str] = Field(default_factory=list)
    improved_areas: List[str] = Field(default_factory=list)
    score_delta: Optional[float] = None
    memory_note: str


class TeacherReviewRequest(BaseModel):
    reviewer: str = Field(..., min_length=1, max_length=64)
    override_overall: Optional[float] = None
    approved: bool = True
    teacher_note: str = Field(..., min_length=1, max_length=2000)


class TeacherReviewRecord(BaseModel):
    submission_id: str
    reviewer: str
    override_overall: Optional[float] = None
    approved: bool
    teacher_note: str
    reviewed_at: str


class EvaluationResponse(BaseModel):
    submission_id: str
    learner_id: str
    exam_type: ExamType
    status: Literal["completed", "needs_human_review", "blocked"]
    engine_mode: Literal["llm", "local_deterministic"]
    overall_score: Optional[float] = None
    max_score: float
    dimensions: List[DimensionScore] = Field(default_factory=list)
    sentences: List[str] = Field(default_factory=list)
    sentence_issues: List[SentenceIssue] = Field(default_factory=list)
    drills: List[TargetedDrill] = Field(default_factory=list)
    strengths: List[str] = Field(default_factory=list)
    priority_next_step: Optional[str] = None
    memory_reflection: Optional[MemoryReflection] = None
    validation: ValidationReport
    needs_human_review: bool = False
    review_reason: Optional[str] = None
    teacher_review: Optional[TeacherReviewRecord] = None
    ephemeral: bool = False
    traces: List[StepTrace] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
