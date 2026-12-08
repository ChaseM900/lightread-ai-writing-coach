from lightread.rubrics import compute_deterministic_overall
from lightread.schemas import (
    DimensionScore,
    ExamType,
    IssueCategory,
    RawModelDiagnosis,
    SentenceIssue,
    Severity,
)
from lightread.validator import validate_and_ground


def _valid_ielts_dims(scores=(7.0, 6.5, 6.0, 6.5)):
    names = [
        "Task Response",
        "Coherence and Cohesion",
        "Lexical Resource",
        "Grammatical Range and Accuracy",
    ]
    return [
        DimensionScore(dimension=n, score=s, max_score=9.0, rationale=f"Evidence for {n}.")
        for n, s in zip(names, scores)
    ]


def test_deterministic_overall_ignores_hallucinated_model_arithmetic():
    sentences = ["Remote work saves commuting time.", "However, teams still need clear documentation."]
    diag = RawModelDiagnosis(
        dimensions=_valid_ielts_dims((6.0, 6.5, 6.0, 5.5)),  # exact mean = 6.0
        reported_overall=8.5,  # hallucinated score inflation by LLM
        sentence_issues=[],
        strengths=["Clear stance"],
        priority_next_step="Expand examples.",
        confidence=0.9,
    )
    report, grounded = validate_and_ground(ExamType.IELTS, sentences, diag)
    assert report.passed is True
    assert report.computed_overall == 6.0
    assert any("overall_recomputed" in w for w in report.warnings)
    assert grounded == []


def test_ungrounded_hallucinated_quote_is_dropped():
    sentences = [
        "Remote work saves commuting time.",
        "However, many companies is worried about collaboration.",
    ]
    diag = RawModelDiagnosis(
        dimensions=_valid_ielts_dims(),
        sentence_issues=[
            SentenceIssue(
                sentence_index=1,
                original_quote="companies is",
                category=IssueCategory.GRAMMAR,
                severity=Severity.HIGH,
                explanation="Subject-verb mismatch.",
                suggested_revision="companies are",
            ),
            SentenceIssue(
                sentence_index=0,
                original_quote="this quote never existed in the essay",
                category=IssueCategory.LEXICAL,
                severity=Severity.LOW,
                explanation="Hallucinated citation.",
            ),
        ],
        strengths=["Good structure"],
        priority_next_step="Fix agreement.",
        confidence=0.88,
    )
    report, grounded = validate_and_ground(ExamType.IELTS, sentences, diag)
    assert report.passed is True  # 1/2 = 0.5 >= threshold
    assert report.dropped_ungrounded_issues == 1
    assert report.grounding_rate == 0.5
    assert len(grounded) == 1
    assert grounded[0].original_quote == "companies is"


def test_mostly_ungrounded_issues_fail_validation_gate():
    sentences = ["Students benefit from structured feedback."]
    diag = RawModelDiagnosis(
        dimensions=_valid_ielts_dims(),
        sentence_issues=[
            SentenceIssue(sentence_index=0, original_quote="fake one", category=IssueCategory.GRAMMAR, severity=Severity.HIGH, explanation="x"),
            SentenceIssue(sentence_index=9, original_quote="oob", category=IssueCategory.LEXICAL, severity=Severity.LOW, explanation="y"),
        ],
        strengths=[],
        priority_next_step="Revise.",
    )
    report, grounded = validate_and_ground(ExamType.IELTS, sentences, diag)
    assert report.passed is False
    assert any("low_grounding_rate" in e for e in report.errors)
    assert len(grounded) == 0


def test_missing_or_out_of_range_dimension_fails_gate():
    sentences = ["One sentence here."]
    dims = _valid_ielts_dims()[:3]  # missing Grammatical Range
    diag = RawModelDiagnosis(dimensions=dims, priority_next_step="Add detail.")
    report, _ = validate_and_ground(ExamType.IELTS, sentences, diag)
    assert report.passed is False
    assert any("missing_dimension" in e for e in report.errors)

    bad_dims = _valid_ielts_dims((10.5, 6.0, 6.0, 6.0))
    diag2 = RawModelDiagnosis(dimensions=bad_dims, priority_next_step="Check range.")
    report2, _ = validate_and_ground(ExamType.IELTS, sentences, diag2)
    assert report2.passed is False
    assert any("score_out_of_range" in e for e in report2.errors)


def test_toefl_and_gaokao_weighted_deterministic_math():
    toefl_score = compute_deterministic_overall(
        ExamType.TOEFL,
        {
            "Task Fulfillment & Development": 4.0,
            "Organization & Progression": 4.5,
            "Lexical Precision": 3.5,
            "Syntactic Variety & Accuracy": 4.0,
        },
    )
    assert toefl_score == 4.0

    gaokao_score = compute_deterministic_overall(
        ExamType.GAOKAO,
        {
            "Content Completeness": 22.0,
            "Coherence and Structure": 20.0,
            "Vocabulary & Expression": 21.0,
            "Grammar & Mechanics": 19.0,
        },
    )
    assert gaokao_score == 20.5
