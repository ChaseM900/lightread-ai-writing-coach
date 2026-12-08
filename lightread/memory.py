from __future__ import annotations

import json
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .schemas import (
    EvaluationResponse,
    IssueCategory,
    MemoryReflection,
    SentenceIssue,
    TeacherReviewRecord,
    TeacherReviewRequest,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class LearnerMemoryStore:
    """
    SQLite-backed learner long-term memory + idempotency + teacher review store.
    Supports ephemeral mode where raw essay text is NEVER written to disk.
    """

    def __init__(self, db_path: str | Path = "lightread_memory.sqlite3") -> None:
        self.db_path = str(db_path)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS submissions (
                    submission_id TEXT PRIMARY KEY,
                    learner_id TEXT NOT NULL,
                    exam_type TEXT NOT NULL,
                    idempotency_key TEXT UNIQUE,
                    ephemeral INTEGER NOT NULL DEFAULT 0,
                    essay_text TEXT,
                    overall_score REAL,
                    issue_counts_json TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_submissions_learner
                    ON submissions (learner_id, created_at);

                CREATE TABLE IF NOT EXISTS teacher_reviews (
                    submission_id TEXT PRIMARY KEY,
                    reviewer TEXT NOT NULL,
                    override_overall REAL,
                    approved INTEGER NOT NULL,
                    teacher_note TEXT NOT NULL,
                    reviewed_at TEXT NOT NULL,
                    FOREIGN KEY (submission_id) REFERENCES submissions(submission_id)
                );
                """
            )

    def get_by_idempotency_key(self, idempotency_key: str) -> Optional[EvaluationResponse]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT response_json FROM submissions WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if not row:
                return None
            return EvaluationResponse.model_validate_json(row["response_json"])

    def get_submission(self, submission_id: str) -> Optional[EvaluationResponse]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT response_json FROM submissions WHERE submission_id = ?",
                (submission_id,),
            ).fetchone()
            if not row:
                return None
            resp = EvaluationResponse.model_validate_json(row["response_json"])
            rev = conn.execute(
                "SELECT * FROM teacher_reviews WHERE submission_id = ?",
                (submission_id,),
            ).fetchone()
            if rev:
                resp.teacher_review = TeacherReviewRecord(
                    submission_id=rev["submission_id"],
                    reviewer=rev["reviewer"],
                    override_overall=rev["override_overall"],
                    approved=bool(rev["approved"]),
                    teacher_note=rev["teacher_note"],
                    reviewed_at=rev["reviewed_at"],
                )
            return resp

    def get_learner_history(self, learner_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT submission_id, exam_type, overall_score, issue_counts_json, ephemeral, created_at
                FROM submissions
                WHERE learner_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (learner_id, limit),
            ).fetchall()
        history = []
        for r in rows:
            history.append(
                {
                    "submission_id": r["submission_id"],
                    "exam_type": r["exam_type"],
                    "overall_score": r["overall_score"],
                    "issue_counts": json.loads(r["issue_counts_json"]),
                    "ephemeral": bool(r["ephemeral"]),
                    "created_at": r["created_at"],
                }
            )
        return history

    def build_reflection(
        self,
        learner_id: str,
        exam_type: str,
        current_score: Optional[float],
        current_issues: List[SentenceIssue],
    ) -> MemoryReflection:
        history = self.get_learner_history(learner_id, limit=8)
        prior_count = len(history)
        if prior_count == 0:
            return MemoryReflection(
                prior_submissions=0,
                recurring_weaknesses=[],
                improved_areas=[],
                score_delta=None,
                memory_note="First recorded submission for this learner; baseline profile initialized.",
            )

        current_counts = Counter(i.category.value for i in current_issues)
        historical_totals: Counter[str] = Counter()
        same_exam_scores: List[float] = []
        latest_counts: Dict[str, int] = history[0]["issue_counts"]

        for rec in history:
            for k, v in rec["issue_counts"].items():
                historical_totals[k] += v
            if rec["exam_type"] == exam_type and rec["overall_score"] is not None:
                same_exam_scores.append(float(rec["overall_score"]))

        # Recurring: appeared previously AND still appears now
        recurring = [
            cat
            for cat, cnt in current_counts.items()
            if cnt > 0 and historical_totals.get(cat, 0) > 0
        ]
        # Improved: appeared in the immediately preceding submission, now reduced to 0
        improved = [
            cat
            for cat, prev_cnt in latest_counts.items()
            if prev_cnt > 0 and current_counts.get(cat, 0) == 0
        ]

        score_delta: Optional[float] = None
        if current_score is not None and same_exam_scores:
            score_delta = round(current_score - same_exam_scores[0], 2)

        parts: List[str] = [f"Compared against {prior_count} prior submission(s)."]
        if score_delta is not None:
            sign = "+" if score_delta >= 0 else ""
            parts.append(f"Score change vs. last {exam_type.upper()}: {sign}{score_delta}.")
        if recurring:
            parts.append(f"Recurring focus areas: {', '.join(sorted(recurring))}.")
        if improved:
            parts.append(f"Improved since last draft: {', '.join(sorted(improved))}.")

        return MemoryReflection(
            prior_submissions=prior_count,
            recurring_weaknesses=sorted(recurring),
            improved_areas=sorted(improved),
            score_delta=score_delta,
            memory_note=" ".join(parts),
        )

    def save_submission(
        self,
        response: EvaluationResponse,
        essay_text: str,
        idempotency_key: Optional[str] = None,
    ) -> None:
        issue_counts = dict(Counter(i.category.value for i in response.sentence_issues))
        stored_essay = None if response.ephemeral else essay_text
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO submissions (
                    submission_id, learner_id, exam_type, idempotency_key,
                    ephemeral, essay_text, overall_score, issue_counts_json,
                    response_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    response.submission_id,
                    response.learner_id,
                    response.exam_type.value,
                    idempotency_key,
                    1 if response.ephemeral else 0,
                    stored_essay,
                    response.overall_score,
                    json.dumps(issue_counts, ensure_ascii=False),
                    response.model_dump_json(),
                    _utc_now(),
                ),
            )

    def save_teacher_review(
        self, submission_id: str, req: TeacherReviewRequest
    ) -> Optional[TeacherReviewRecord]:
        existing = self.get_submission(submission_id)
        if not existing:
            return None
        record = TeacherReviewRecord(
            submission_id=submission_id,
            reviewer=req.reviewer,
            override_overall=req.override_overall,
            approved=req.approved,
            teacher_note=req.teacher_note,
            reviewed_at=_utc_now(),
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO teacher_reviews (
                    submission_id, reviewer, override_overall, approved, teacher_note, reviewed_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    record.submission_id,
                    record.reviewer,
                    record.override_overall,
                    1 if record.approved else 0,
                    record.teacher_note,
                    record.reviewed_at,
                ),
            )
            if req.override_overall is not None:
                existing.overall_score = req.override_overall
            existing.teacher_review = record
            existing.needs_human_review = False
            existing.status = "completed"
            conn.execute(
                "UPDATE submissions SET overall_score = ?, response_json = ? WHERE submission_id = ?",
                (existing.overall_score, existing.model_dump_json(), submission_id),
            )
        return record

    def get_learner_profile(self, learner_id: str) -> Dict[str, Any]:
        history = self.get_learner_history(learner_id, limit=20)
        cat_totals: Counter[str] = Counter()
        for h in history:
            for k, v in h["issue_counts"].items():
                cat_totals[k] += v
        top_weaknesses = [k for k, _ in cat_totals.most_common(3)]
        return {
            "learner_id": learner_id,
            "total_submissions": len(history),
            "top_weaknesses": top_weaknesses,
            "category_totals": dict(cat_totals),
            "recent_history": history,
        }
