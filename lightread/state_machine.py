from __future__ import annotations

import time
import uuid
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple

from .analyzer import LocalDeterministicAnalyzer, WritingAnalyzer, build_targeted_drills
from .memory import LearnerMemoryStore
from .rubrics import get_rubric
from .schemas import (
    EvaluationRequest,
    EvaluationResponse,
    RawModelDiagnosis,
    StepTrace,
    ValidationReport,
)
from .segmentation import check_input_guardrails, extract_features
from .validator import validate_and_ground


class WritingCoachEngine:
    """
    Explicit finite-state workflow separating LLM diagnosis from deterministic control:
    1. GUARDRAIL_INPUT    — block empty/non-English/prompt-injection inputs pre-call
    2. IDEMPOTENCY_CHECK  — return cached response if idempotency_key already processed
    3. RETRIEVE_MEMORY    — fetch learner's structured long-term weakness history
    4. DIAGNOSE           — call analyzer under retry + timeout budget; fallback safely
    5. VALIDATE_GATE      — deterministic score math + strict sentence-quote grounding
    6. PRACTICE_&_PERSIST — generate targeted drills, compute memory delta, save state
    """

    def __init__(
        self,
        memory: LearnerMemoryStore,
        analyzer: Optional[WritingAnalyzer] = None,
        max_retries: int = 2,
        timeout_sec: float = 20.0,
    ) -> None:
        self.memory = memory
        self.analyzer = analyzer or LocalDeterministicAnalyzer()
        self.max_retries = max_retries
        self.timeout_sec = timeout_sec

    def _time_ms(self, t0: float) -> float:
        return round((time.monotonic() - t0) * 1000.0, 2)

    def evaluate_stream(
        self, req: EvaluationRequest
    ) -> Generator[Dict[str, Any], None, EvaluationResponse]:
        """Yields structured SSE progress events and finishes with the final EvaluationResponse."""
        t_total = time.monotonic()
        traces: List[StepTrace] = []
        spec = get_rubric(req.exam_type)
        submission_id = f"sub_{uuid.uuid4().hex[:12]}"

        # Step 1: Idempotency check
        if req.idempotency_key:
            t0 = time.monotonic()
            cached = self.memory.get_by_idempotency_key(req.idempotency_key)
            if cached is not None:
                traces.append(
                    StepTrace(
                        step="idempotency_check",
                        status="ok",
                        duration_ms=self._time_ms(t0),
                        detail=f"cache_hit:{cached.submission_id}",
                    )
                )
                yield {"event": "progress", "step": "idempotency_check", "status": "cache_hit"}
                yield {"event": "result", "data": cached.model_dump(mode="json")}
                return cached

        # Step 2: Deterministic input guardrail
        t0 = time.monotonic()
        ok, block_reason = check_input_guardrails(req.essay)
        if not ok:
            traces.append(
                StepTrace(
                    step="input_guardrail",
                    status="blocked",
                    duration_ms=self._time_ms(t0),
                    detail=block_reason,
                )
            )
            blocked_resp = EvaluationResponse(
                submission_id=submission_id,
                learner_id=req.learner_id,
                exam_type=req.exam_type,
                status="blocked",
                engine_mode="local_deterministic",
                overall_score=None,
                max_score=spec.max_score,
                validation=ValidationReport(passed=False, errors=[block_reason or "blocked"]),
                needs_human_review=False,
                review_reason=block_reason,
                ephemeral=req.ephemeral,
                traces=traces,
                metadata={"blocked_reason": block_reason},
            )
            yield {"event": "progress", "step": "input_guardrail", "status": "blocked", "detail": block_reason}
            yield {"event": "result", "data": blocked_resp.model_dump(mode="json")}
            return blocked_resp

        features = extract_features(req.essay)
        traces.append(
            StepTrace(
                step="input_guardrail",
                status="ok",
                duration_ms=self._time_ms(t0),
                detail=f"words={features.word_count},sentences={len(features.sentences)}",
            )
        )
        yield {
            "event": "progress",
            "step": "input_guardrail",
            "status": "ok",
            "detail": f"Segmented {len(features.sentences)} sentences ({features.word_count} words).",
        }

        # Step 3: Retrieve learner long-term memory
        t0 = time.monotonic()
        learner_profile = self.memory.get_learner_profile(req.learner_id)
        traces.append(
            StepTrace(
                step="retrieve_memory",
                status="ok",
                duration_ms=self._time_ms(t0),
                detail=f"prior_submissions={learner_profile['total_submissions']}",
            )
        )
        yield {
            "event": "progress",
            "step": "retrieve_memory",
            "status": "ok",
            "detail": f"Loaded learner profile ({learner_profile['total_submissions']} prior drafts).",
        }

        # Step 4: Diagnose with retry + timeout budget + deterministic fallback
        t0 = time.monotonic()
        diagnosis: Optional[RawModelDiagnosis] = None
        last_err: Optional[str] = None
        attempts = 0
        degraded = False
        engine_mode = "llm" if self.analyzer.mode == "llm" else "local_deterministic"

        for attempt in range(1, self.max_retries + 2):
            attempts = attempt
            if time.monotonic() - t_total > self.timeout_sec:
                last_err = "budget_timeout_exceeded"
                break
            try:
                candidate = self.analyzer.diagnose(
                    exam_type=req.exam_type,
                    prompt=req.prompt,
                    essay=req.essay,
                    features=features,
                    memory_context=learner_profile,
                )
                # Quick pre-check inside retry loop: if schema passes validation, accept
                val_report, grounded_issues = validate_and_ground(
                    req.exam_type, features.sentences, candidate
                )
                if val_report.passed:
                    diagnosis = candidate
                    break
                last_err = ";".join(val_report.errors)
            except Exception as exc:
                last_err = f"{type(exc).__name__}:{exc}"

        if diagnosis is None:
            # Graceful degradation: route to human review with deterministic baseline or explicit failure
            degraded = True
            traces.append(
                StepTrace(
                    step="diagnose",
                    status="degraded",
                    duration_ms=self._time_ms(t0),
                    attempt=attempts,
                    detail=f"analyzer_failed:{last_err}",
                )
            )
            resp = EvaluationResponse(
                submission_id=submission_id,
                learner_id=req.learner_id,
                exam_type=req.exam_type,
                status="needs_human_review",
                engine_mode=engine_mode,
                overall_score=None,
                max_score=spec.max_score,
                sentences=features.sentences,
                validation=ValidationReport(passed=False, errors=[last_err or "diagnosis_failed"]),
                needs_human_review=True,
                review_reason=f"Escalated to teacher review after {attempts} attempt(s): {last_err}",
                ephemeral=req.ephemeral,
                traces=traces,
                metadata={"word_count": features.word_count},
            )
            self.memory.save_submission(resp, req.essay, idempotency_key=req.idempotency_key)
            yield {"event": "progress", "step": "diagnose", "status": "degraded", "detail": last_err}
            yield {"event": "result", "data": resp.model_dump(mode="json")}
            return resp

        traces.append(
            StepTrace(
                step="diagnose",
                status="retried" if attempts > 1 else "ok",
                duration_ms=self._time_ms(t0),
                attempt=attempts,
                detail=f"mode={engine_mode},confidence={diagnosis.confidence}",
            )
        )
        yield {"event": "progress", "step": "diagnose", "status": "ok", "detail": f"Completed in {attempts} attempt(s)."}

        # Step 5: Final deterministic validation & grounding gate
        t0 = time.monotonic()
        val_report, grounded_issues = validate_and_ground(req.exam_type, features.sentences, diagnosis)
        traces.append(
            StepTrace(
                step="validate_gate",
                status="ok" if val_report.passed else "degraded",
                duration_ms=self._time_ms(t0),
                detail=f"overall={val_report.computed_overall},grounding={val_report.grounding_rate}",
            )
        )
        yield {
            "event": "progress",
            "step": "validate_gate",
            "status": "ok",
            "detail": f"Deterministic score {val_report.computed_overall}/{spec.max_score}, grounding {int(val_report.grounding_rate*100)}%.",
        }

        # Step 6: Memory reflection + targeted drills + persistence
        t0 = time.monotonic()
        reflection = self.memory.build_reflection(
            learner_id=req.learner_id,
            exam_type=req.exam_type.value,
            current_score=val_report.computed_overall,
            current_issues=grounded_issues,
        )
        drills = build_targeted_drills(grounded_issues, features.sentences, reflection)

        needs_review = (diagnosis.confidence < 0.65) or (val_report.dropped_ungrounded_issues > 0)
        review_reason = None
        if diagnosis.confidence < 0.65:
            review_reason = f"Low confidence ({diagnosis.confidence:.2f}) — flagged for teacher verification."
        elif val_report.dropped_ungrounded_issues > 0:
            review_reason = f"Stripped {val_report.dropped_ungrounded_issues} ungrounded citation(s); teacher check recommended."

        response = EvaluationResponse(
            submission_id=submission_id,
            learner_id=req.learner_id,
            exam_type=req.exam_type,
            status="needs_human_review" if needs_review else "completed",
            engine_mode=engine_mode,
            overall_score=val_report.computed_overall,
            max_score=spec.max_score,
            dimensions=diagnosis.dimensions,
            sentences=features.sentences,
            sentence_issues=grounded_issues,
            drills=drills,
            strengths=diagnosis.strengths,
            priority_next_step=diagnosis.priority_next_step,
            memory_reflection=reflection,
            validation=val_report,
            needs_human_review=needs_review,
            review_reason=review_reason,
            ephemeral=req.ephemeral,
            traces=traces,
            metadata={
                "word_count": features.word_count,
                "unique_word_ratio": features.unique_word_ratio,
                "avg_sentence_len": features.avg_sentence_len,
                "paragraph_count": features.paragraph_count,
            },
        )
        traces.append(
            StepTrace(
                step="practice_and_persist",
                status="ok",
                duration_ms=self._time_ms(t0),
                detail=f"drills={len(drills)},ephemeral={req.ephemeral}",
            )
        )
        response.traces = traces
        self.memory.save_submission(response, req.essay, idempotency_key=req.idempotency_key)

        yield {"event": "progress", "step": "practice_and_persist", "status": "ok", "detail": f"Generated {len(drills)} targeted drill(s)."}
        yield {"event": "result", "data": response.model_dump(mode="json")}
        return response

    def evaluate(self, req: EvaluationRequest) -> EvaluationResponse:
        gen = self.evaluate_stream(req)
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            return stop.value
