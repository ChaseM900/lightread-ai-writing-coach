from __future__ import annotations

import re
from typing import List, Tuple

from .rubrics import compute_deterministic_overall, get_rubric
from .schemas import ExamType, RawModelDiagnosis, SentenceIssue, ValidationReport


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).lower()


def validate_and_ground(
    exam_type: ExamType,
    sentences: List[str],
    diagnosis: RawModelDiagnosis,
) -> Tuple[ValidationReport, List[SentenceIssue]]:
    """
    Deterministic validation gate (anti-hallucination + arithmetic audit):
    1. All required rubric dimensions present and within [0, max_score].
    2. Final overall score is ALWAYS computed deterministically from rubric weights.
    3. Every sentence-level diagnosis MUST ground to a real segmented sentence quote.
       Ungrounded/hallucinated issues are stripped and counted.
    """
    spec = get_rubric(exam_type)
    errors: List[str] = []
    warnings: List[str] = []

    dim_map = {}
    for d in diagnosis.dimensions:
        if d.dimension in dim_map:
            errors.append(f"duplicate_dimension:{d.dimension}")
        if d.score < 0 or d.score > spec.max_score:
            errors.append(f"score_out_of_range:{d.dimension}={d.score}")
        if d.max_score != spec.max_score:
            warnings.append(f"normalized_max_score:{d.dimension}")
            d.max_score = spec.max_score
        if not d.rationale.strip():
            errors.append(f"empty_rationale:{d.dimension}")
        dim_map[d.dimension] = d.score

    for req_dim in spec.dimensions:
        if req_dim not in dim_map:
            errors.append(f"missing_dimension:{req_dim}")

    computed_overall = None
    if not any(e.startswith(("missing_dimension", "score_out_of_range")) for e in errors):
        computed_overall = compute_deterministic_overall(exam_type, dim_map)
        if diagnosis.reported_overall is not None:
            if abs(diagnosis.reported_overall - computed_overall) > spec.step:
                warnings.append(
                    f"overall_recomputed:model={diagnosis.reported_overall}->deterministic={computed_overall}"
                )

    # Sentence grounding audit: verify every cited quote exists inside the referenced sentence
    grounded_issues: List[SentenceIssue] = []
    seen_keys = set()
    total_issues = len(diagnosis.sentence_issues)
    dropped = 0

    for issue in diagnosis.sentence_issues:
        idx = issue.sentence_index
        if idx < 0 or idx >= len(sentences):
            dropped += 1
            warnings.append(f"dropped_oob_sentence_index:{idx}")
            continue
        target_sentence = _norm(sentences[idx])
        quote = _norm(issue.original_quote)
        if not quote or quote not in target_sentence:
            dropped += 1
            warnings.append(f"dropped_ungrounded_quote:idx={idx}")
            continue

        dedup_key = (idx, issue.category.value, quote)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        grounded_issues.append(issue)

    grounding_rate = 1.0 if total_issues == 0 else round((total_issues - dropped) / total_issues, 3)
    if total_issues > 0 and grounding_rate < 0.5:
        errors.append(f"low_grounding_rate:{grounding_rate}")

    if diagnosis.confidence < 0.65:
        warnings.append(f"low_model_confidence:{diagnosis.confidence}")

    passed = len(errors) == 0
    report = ValidationReport(
        passed=passed,
        errors=errors,
        warnings=warnings,
        computed_overall=computed_overall,
        grounding_rate=grounding_rate,
        dropped_ungrounded_issues=dropped,
    )
    return report, grounded_issues
