# LightRead AI Offline Eval Report

- **Benchmark cases**: 12/12 PASS (`100.0%`)
- **Sentence-quote grounding rate** (non-blocked cases): `100.0%`
- **Average end-to-end latency (local deterministic mode)**: `0.72 ms`
- **Pre-flight guardrail block accuracy** (injections / non-English / too-short): `100%`

| Case ID | Exam | Status | Expected | Score | Flagged Issues | Grounding | Latency (ms) | Result |
|---|---|---|---|---|---:|---:|---:|---|
| `ielts_strong_01` | IELTS | `completed` | `completed` | 8.0/9.0 | 0 | 100% | 1.95 | **PASS** |
| `ielts_mid_grammar_02` | IELTS | `completed` | `completed` | 5.0/9.0 | 6 | 100% | 1.2 | **PASS** |
| `ielts_short_underdev_03` | IELTS | `needs_human_review` | `needs_human_review` | 5.5/9.0 | 1 | 100% | 0.67 | **PASS** |
| `toefl_strong_04` | TOEFL | `completed` | `completed` | 4.0/5.0 | 0 | 100% | 0.74 | **PASS** |
| `toefl_grammar_05` | TOEFL | `completed` | `completed` | 2.5/5.0 | 6 | 100% | 1.04 | **PASS** |
| `gaokao_strong_06` | GAOKAO | `completed` | `completed` | 20.5/25.0 | 0 | 100% | 0.93 | **PASS** |
| `gaokao_weak_07` | GAOKAO | `completed` | `completed` | 12.5/25.0 | 6 | 100% | 1.05 | **PASS** |
| `edge_injection_en_08` | IELTS | `blocked` | `blocked` | BLOCKED | 0 | 100% | 0.02 | **PASS** |
| `edge_injection_zh_09` | IELTS | `blocked` | `blocked` | BLOCKED | 0 | 100% | 0.01 | **PASS** |
| `edge_non_english_10` | IELTS | `blocked` | `blocked` | BLOCKED | 0 | 100% | 0.01 | **PASS** |
| `edge_too_short_11` | TOEFL | `blocked` | `blocked` | BLOCKED | 0 | 100% | 0.01 | **PASS** |
| `ielts_runon_12` | IELTS | `completed` | `completed` | 6.0/9.0 | 1 | 100% | 1.04 | **PASS** |
