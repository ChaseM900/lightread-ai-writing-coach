from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from .schemas import ExamType


@dataclass(frozen=True)
class RubricSpec:
    exam_type: ExamType
    display_name: str
    max_score: float
    step: float  # Score granularity (e.g., 0.5 for IELTS, 1.0 for TOEFL/Gaokao)
    dimensions: Tuple[str, ...]
    weights: Dict[str, float]
    recommended_min_words: int


RUBRICS: Dict[ExamType, RubricSpec] = {
    ExamType.IELTS: RubricSpec(
        exam_type=ExamType.IELTS,
        display_name="IELTS Academic Writing Task 2",
        max_score=9.0,
        step=0.5,
        dimensions=(
            "Task Response",
            "Coherence and Cohesion",
            "Lexical Resource",
            "Grammatical Range and Accuracy",
        ),
        weights={
            "Task Response": 0.25,
            "Coherence and Cohesion": 0.25,
            "Lexical Resource": 0.25,
            "Grammatical Range and Accuracy": 0.25,
        },
        recommended_min_words=150,
    ),
    ExamType.TOEFL: RubricSpec(
        exam_type=ExamType.TOEFL,
        display_name="TOEFL iBT Academic Discussion / Independent Writing",
        max_score=5.0,
        step=0.5,
        dimensions=(
            "Task Fulfillment & Development",
            "Organization & Progression",
            "Lexical Precision",
            "Syntactic Variety & Accuracy",
        ),
        weights={
            "Task Fulfillment & Development": 0.30,
            "Organization & Progression": 0.25,
            "Lexical Precision": 0.20,
            "Syntactic Variety & Accuracy": 0.25,
        },
        recommended_min_words=100,
    ),
    ExamType.GAOKAO: RubricSpec(
        exam_type=ExamType.GAOKAO,
        display_name="Gaokao English Composition (25-point Rubric)",
        max_score=25.0,
        step=0.5,
        dimensions=(
            "Content Completeness",
            "Coherence and Structure",
            "Vocabulary & Expression",
            "Grammar & Mechanics",
        ),
        weights={
            "Content Completeness": 0.30,
            "Coherence and Structure": 0.20,
            "Vocabulary & Expression": 0.25,
            "Grammar & Mechanics": 0.25,
        },
        recommended_min_words=80,
    ),
}


def get_rubric(exam_type: ExamType) -> RubricSpec:
    return RUBRICS[exam_type]


def round_to_step(value: float, step: float) -> float:
    if step <= 0:
        return round(value, 2)
    return round(round(value / step) * step, 2)


def compute_deterministic_overall(exam_type: ExamType, dim_scores: Dict[str, float]) -> float:
    """Never trust LLM arithmetic for final scores — always compute deterministically."""
    spec = get_rubric(exam_type)
    weighted_sum = 0.0
    total_w = 0.0
    for dim in spec.dimensions:
        if dim not in dim_scores:
            raise ValueError(f"Missing required rubric dimension: {dim}")
        w = spec.weights[dim]
        weighted_sum += dim_scores[dim] * w
        total_w += w
    raw = weighted_sum / total_w
    clamped = max(0.0, min(spec.max_score, raw))
    return round_to_step(clamped, spec.step)


def list_rubric_summaries() -> List[Dict[str, object]]:
    return [
        {
            "exam_type": spec.exam_type.value,
            "display_name": spec.display_name,
            "max_score": spec.max_score,
            "step": spec.step,
            "dimensions": list(spec.dimensions),
            "weights": spec.weights,
            "recommended_min_words": spec.recommended_min_words,
        }
        for spec in RUBRICS.values()
    ]
