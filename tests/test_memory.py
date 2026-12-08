import sqlite3

from lightread.analyzer import LocalDeterministicAnalyzer
from lightread.memory import LearnerMemoryStore
from lightread.schemas import EvaluationRequest, ExamType, TeacherReviewRequest
from lightread.state_machine import WritingCoachEngine

DRAFT_1 = (
    "Although remote work saves time, but companies is still concerned about teamwork. "
    "There have some communication delays when teammates work in different time zones. "
    "Because schedules vary, so managers should clarify goals."
)

DRAFT_2_IMPROVED = (
    "Remote work has reshaped how distributed teams coordinate across regions. "
    "Although eliminating daily commutes preserves deep focus, organizations must establish explicit written rituals to prevent misunderstandings. "
    "Consequently, teams that document decisions clearly sustain both autonomy and accountability. "
    "Moreover, periodic in-person workshops reinforce trust during onboarding and strategic planning."
)

PROMPT = "Discuss whether remote work improves team productivity."


def test_long_term_memory_tracks_improvement_and_score_delta(tmp_path):
    store = LearnerMemoryStore(tmp_path / "mem.sqlite3")
    engine = WritingCoachEngine(memory=store, analyzer=LocalDeterministicAnalyzer())

    r1 = engine.evaluate(EvaluationRequest(learner_id="alice", exam_type=ExamType.IELTS, prompt=PROMPT, essay=DRAFT_1))
    assert r1.memory_reflection.prior_submissions == 0

    r2 = engine.evaluate(
        EvaluationRequest(learner_id="alice", exam_type=ExamType.IELTS, prompt=PROMPT, essay=DRAFT_2_IMPROVED)
    )
    assert r2.memory_reflection.prior_submissions == 1
    assert r2.memory_reflection.score_delta is not None
    assert r2.memory_reflection.score_delta > 0
    assert "grammar" in r2.memory_reflection.improved_areas

    profile = store.get_learner_profile("alice")
    assert profile["total_submissions"] == 2
    assert "grammar" in profile["top_weaknesses"]


def test_ephemeral_mode_never_persists_raw_essay_text(tmp_path):
    db_file = tmp_path / "priv.sqlite3"
    store = LearnerMemoryStore(db_file)
    engine = WritingCoachEngine(memory=store, analyzer=LocalDeterministicAnalyzer())

    r = engine.evaluate(
        EvaluationRequest(
            learner_id="private_user",
            exam_type=ExamType.IELTS,
            prompt=PROMPT,
            essay=DRAFT_2_IMPROVED,
            ephemeral=True,
        )
    )
    assert r.ephemeral is True
    conn = sqlite3.connect(db_file)
    row = conn.execute("SELECT essay_text, ephemeral FROM submissions WHERE submission_id = ?", (r.submission_id,)).fetchone()
    conn.close()
    assert row[0] is None
    assert row[1] == 1


def test_teacher_review_overrides_score_and_clears_review_flag(tmp_path):
    store = LearnerMemoryStore(tmp_path / "rev.sqlite3")
    engine = WritingCoachEngine(memory=store, analyzer=LocalDeterministicAnalyzer())

    r = engine.evaluate(EvaluationRequest(learner_id="bob", exam_type=ExamType.IELTS, prompt=PROMPT, essay=DRAFT_1))
    review = store.save_teacher_review(
        r.submission_id,
        TeacherReviewRequest(
            reviewer="Instructor Mao",
            override_overall=6.0,
            approved=True,
            teacher_note="Adjusted band after human review of argument clarity.",
        ),
    )
    assert review is not None
    reloaded = store.get_submission(r.submission_id)
    assert reloaded.overall_score == 6.0
    assert reloaded.needs_human_review is False
    assert reloaded.teacher_review.reviewer == "Instructor Mao"
