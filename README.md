# LightRead AI Writing Coach

**Rubric-grounded English writing diagnosis, targeted revision drills, long-term learner memory, and deterministic evaluation gates.**

> **Honest Scope Disclosure**: LightRead AI started as an English tutoring rubric prototype and has been engineered here as a standalone FastAPI + SQLite + SSE reference service. Out of the box, it runs in **zero-key local deterministic mode** so reviewers can run the workbench, SSE stream, and test suite immediately without external API credentials; setting `LIGHTREAD_LLM_API_KEY` switches diagnosis to any OpenAI-compatible LLM endpoint (OpenAI / DeepSeek / Gemini) under the exact same schema, grounding gate, retry/timeout budget, and teacher-review workflow. No unmeasured student score-gain claims are made.

---

## Why This Architecture

Most AI writing wrappers fail in real educational products for four engineering reasons:
1. **Unverified quotes & hallucinated errors** — the model critiques sentences or mistakes the student never wrote.
2. **Inconsistent score arithmetic** — the model prints four dimension scores that do not match the reported overall band.
3. **Stateless feedback** — every draft starts from scratch instead of remembering recurring weaknesses across revisions.
4. **No failure recovery or teacher gate** — prompt injections, malformed JSON, or low-confidence drafts leak directly to learners.

LightRead AI separates **probabilistic diagnosis** from **deterministic control**:

```text
Student Essay + Prompt
  │
  ▼
[1. Idempotency Check] ─── cache hit ──▶ Return stored response (no duplicate LLM call)
  │
  ▼
[2. Pre-Flight Guardrail] ─ injection / empty / non-English / >12k chars ─▶ BLOCKED
  │
  ▼
[3. Learner Memory Retrieval] (SQLite: prior drafts, recurring error profile)
  │
  ▼
[4. Writing Analyzer] (Retry budget + timeout budget; LLM or Local Deterministic)
  │  └─ exhausted / timeout ──▶ Graceful Escalation (needs_human_review = true)
  ▼
[5. Deterministic Validation Gate]
  ├── Required rubric dimensions & range audit (IELTS / TOEFL / Gaokao)
  ├── Weighted overall score ALWAYS computed in Python (ignores LLM arithmetic)
  └── Sentence-quote grounding audit (strips any citation not found in source sentence)
  │
  ▼
[6. Targeted Drills + Memory Delta + Teacher Review Gate]
  └── Optional ephemeral=true mode (raw essay text NEVER written to SQLite)
```

---

## Key Capabilities

- **Multi-Exam Rubric Engine** (`lightread/rubrics.py`): Built-in weighted rubrics for **IELTS Task 2 (0–9.0, 0.5 step)**, **TOEFL Writing (0–5.0)**, and **Gaokao English (0–25.0)**.
- **Strict Sentence-Grounded Validation Gate** (`lightread/validator.py`): Verifies every flagged `sentence_index` and `original_quote` against deterministic sentence segmentation (`lightread/segmentation.py`), computes grounding rate, and drops ungrounded hallucinations.
- **Long-Term Learner Memory (`Understand → Practice → Reflect`)** (`lightread/memory.py`): Tracks recurring weaknesses, newly resolved categories, and score deltas across drafts in SQLite; supports `ephemeral: true` privacy mode where raw essays are never persisted.
- **Explicit State Machine & SSE Streaming** (`lightread/state_machine.py`, `lightread/api.py`):
  - `POST /api/v1/evaluate` — synchronous structured evaluation with `idempotency_key` support
  - `POST /api/v1/evaluate/stream` — Server-Sent Events (`event: progress` + `event: result`) for live step status
  - `POST /api/v1/reviews/{submission_id}` — Teacher Human-in-the-Loop score override & approval
  - `GET /api/v1/learners/{learner_id}/memory` — Learner longitudinal weakness profile
  - `GET /api/v1/rubrics` & `GET /api/v1/health`
- **Minimalist Interactive Workbench** (`static/index.html`): Zero-build editorial web UI showing live SSE step logs, rubric dimension cards, sentence-grounded issues, targeted drills, teacher review controls, and raw execution trace JSON.

---

## Quick Start

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1) Run automated regression suite (24 tests)
pytest -v

# 2) Run 12-case offline benchmark eval
python evals/run_eval.py

# 3) Launch local FastAPI server + interactive workbench
uvicorn lightread.api:app --reload --port 8000
# Open http://127.0.0.1:8000/ (API docs at /docs)
```

### Optional: Connect a Live LLM Endpoint

```bash
export LIGHTREAD_LLM_API_KEY="your-api-key"
export LIGHTREAD_LLM_BASE_URL="https://api.openai.com/v1"   # or DeepSeek / Gemini OpenAI-compat URL
export LIGHTREAD_LLM_MODEL="gpt-4o-mini"
uvicorn lightread.api:app --port 8000
```

---

## Verification & Offline Eval Summary

- **Unit & Integration Tests (`pytest -v`)**: **24/24 PASS** covering deterministic score math, ungrounded-quote stripping, state-machine retry/timeout/idempotency/degradation, SQLite long-term memory & ephemeral privacy mode, prompt-injection blocking, and FastAPI REST + SSE streaming endpoints.
- **Offline Benchmark (`evals/run_eval.py`)**: **12/12 PASS** across IELTS / TOEFL / Gaokao drafts + adversarial prompt injections (EN & ZH) + non-English / under-length inputs — `100%` sentence grounding rate and `100%` pre-flight guardrail block accuracy. Full breakdown in [`evals/latest_report.md`](evals/latest_report.md).

---

## Related Systems

- **Profile & Overview**: [github.com/ChaseM900](https://github.com/ChaseM900)
- **Career Intelligence Agent (Live Trial)**: [truelinejobs.top/career-agent/trial](https://truelinejobs.top/career-agent/trial) · [Source Verifier Repo](https://github.com/ChaseM900/career-intelligence-agent)
- **FIELDWORK Enterprise FDE Workbench**: [Live Demo](https://truelinejobs.top/workbench/static/editorial-v1054/workspace/index.html?view=workspace)
- **Industrial Energy Diagnostic Sim**: [github.com/ChaseM900/industrial-energy-diagnostic-sim](https://github.com/ChaseM900/industrial-energy-diagnostic-sim)
