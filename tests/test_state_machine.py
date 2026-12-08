import time

from lightread.analyzer import LocalDeterministicAnalyzer, WritingAnalyzer
from lightread.memory import LearnerMemoryStore
from lightread.schemas import EvaluationRequest, ExamType, RawModelDiagnosis
from lightread.state_machine import WritingCoachEngine


SAMPLE_ESSAY = (
    "Although remote work saves commuting time, but many companies is worried about collaboration. "
    "In my opinion, I think clear documentation helps distributed teams stay aligned. "
    "However, onboarding junior members still requires deliberate mentoring."
)
SAMPLE_PROMPT = "Discuss the advantages and disadvantages of remote work."


class FlakyAnalyzer(WritingAnalyzer):
    mode = "llm"

    def __init__(self, fail_times: int):
        self.fail_times = fail_times
        self.calls = 0
        self.fallback = LocalDeterministicAnalyzer()

    def diagnose(self, exam_type, prompt, essay, features, memory_context=None) -> RawModelDiagnosis:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError("transient_upstream_502")
        return self.fallback.diagnose(exam_type, prompt, essay, features, memory_context)


class SlowAnalyzer(WritingAnalyzer):
    mode = "llm"

    def diagnose(self, exam_type, prompt, essay, features, memory_context=None) -> RawModelDiagnosis:
        time.sleep(0.08)
        raise RuntimeError("slow_fail")


def test_state_machine_retries_and_recovers(tmp_path):
    store = LearnerMemoryStore(tmp_path / "m.sqlite3")
    flaky = FlakyAnalyzer(fail_times=1)
    engine = WritingCoachEngine(memory=store, analyzer=flaky, max_retries=2)

    resp = engine.evaluate(
        EvaluationRequest(learner_id="u_retry", exam_type=ExamType.IELTS, prompt=SAMPLE_PROMPT, essay=SAMPLE_ESSAY)
    )
    assert resp.status == "completed"
    assert flaky.calls == 2
    diag_trace = [t for t in resp.traces if t.step == "diagnose"][0]
    assert diag_trace.status == "retried"
    assert diag_trace.attempt == 2


def test_state_machine_degrades_to_human_review_after_exhausted_retries(tmp_path):
    store = LearnerMemoryStore(tmp_path / "m.sqlite3")
    always_fail = FlakyAnalyzer(fail_times=10)
    engine = WritingCoachEngine(memory=store, analyzer=always_fail, max_retries=1)

    resp = engine.evaluate(
        EvaluationRequest(learner_id="u_fail", exam_type=ExamType.IELTS, prompt=SAMPLE_PROMPT, essay=SAMPLE_ESSAY)
    )
    assert resp.status == "needs_human_review"
    assert resp.needs_human_review is True
    assert resp.overall_score is None
    assert always_fail.calls == 2
    assert "Escalated to teacher review" in (resp.review_reason or "")


def test_state_machine_respects_timeout_budget(tmp_path):
    store = LearnerMemoryStore(tmp_path / "m.sqlite3")
    engine = WritingCoachEngine(memory=store, analyzer=SlowAnalyzer(), max_retries=5, timeout_sec=0.05)

    resp = engine.evaluate(
        EvaluationRequest(learner_id="u_timeout", exam_type=ExamType.IELTS, prompt=SAMPLE_PROMPT, essay=SAMPLE_ESSAY)
    )
    assert resp.status == "needs_human_review"
    assert "budget_timeout_exceeded" in (resp.review_reason or "")


def test_idempotency_key_prevents_duplicate_execution(tmp_path):
    store = LearnerMemoryStore(tmp_path / "m.sqlite3")
    flaky = FlakyAnalyzer(fail_times=0)
    engine = WritingCoachEngine(memory=store, analyzer=flaky)

    req = EvaluationRequest(
        learner_id="u_idem",
        exam_type=ExamType.IELTS,
        prompt=SAMPLE_PROMPT,
        essay=SAMPLE_ESSAY,
        idempotency_key="req-key-001",
    )
    r1 = engine.evaluate(req)
    r2 = engine.evaluate(req)
    assert r1.submission_id == r2.submission_id
    assert flaky.calls == 1
