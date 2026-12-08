from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .analyzer import WritingAnalyzer, get_default_analyzer
from .memory import LearnerMemoryStore
from .rubrics import list_rubric_summaries
from .schemas import EvaluationRequest, EvaluationResponse, TeacherReviewRecord, TeacherReviewRequest
from .state_machine import WritingCoachEngine


def create_app(
    db_path: Optional[str | Path] = None,
    analyzer: Optional[WritingAnalyzer] = None,
) -> FastAPI:
    app = FastAPI(
        title="LightRead AI Writing Coach",
        description="Rubric-grounded English writing diagnosis, targeted drills, long-term learner memory, and deterministic eval gates.",
        version="1.0.0",
    )

    resolved_db = db_path or os.getenv("LIGHTREAD_DB_PATH", "lightread_memory.sqlite3")
    memory = LearnerMemoryStore(resolved_db)
    engine = WritingCoachEngine(memory=memory, analyzer=analyzer or get_default_analyzer())

    app.state.memory = memory
    app.state.engine = engine

    static_dir = Path(__file__).resolve().parent.parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/")
    def serve_index():
        index_file = static_dir / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
        return {"service": "LightRead AI Writing Coach", "docs": "/docs"}

    @app.get("/api/v1/health")
    def health():
        return {
            "status": "ok",
            "engine_mode": engine.analyzer.mode,
            "rubrics": [r["exam_type"] for r in list_rubric_summaries()],
        }

    @app.get("/api/v1/rubrics")
    def rubrics():
        return {"rubrics": list_rubric_summaries()}

    @app.post("/api/v1/evaluate", response_model=EvaluationResponse)
    def evaluate_essay(req: EvaluationRequest):
        return engine.evaluate(req)

    @app.post("/api/v1/evaluate/stream")
    def evaluate_essay_stream(req: EvaluationRequest):
        def event_gen():
            for payload in engine.evaluate_stream(req):
                yield f"event: {payload['event']}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    @app.get("/api/v1/submissions/{submission_id}", response_model=EvaluationResponse)
    def get_submission(submission_id: str):
        sub = memory.get_submission(submission_id)
        if not sub:
            raise HTTPException(status_code=404, detail="Submission not found")
        return sub

    @app.post("/api/v1/reviews/{submission_id}", response_model=TeacherReviewRecord)
    def submit_teacher_review(submission_id: str, req: TeacherReviewRequest):
        record = memory.save_teacher_review(submission_id, req)
        if not record:
            raise HTTPException(status_code=404, detail="Submission not found")
        return record

    @app.get("/api/v1/learners/{learner_id}/memory")
    def get_learner_memory(learner_id: str):
        return memory.get_learner_profile(learner_id)

    return app


app = create_app()
