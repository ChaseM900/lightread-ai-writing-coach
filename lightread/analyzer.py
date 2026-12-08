from __future__ import annotations

import json
import os
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

import httpx

from .rubrics import get_rubric, round_to_step
from .schemas import (
    DimensionScore,
    ExamType,
    IssueCategory,
    MemoryReflection,
    RawModelDiagnosis,
    SentenceIssue,
    Severity,
    TargetedDrill,
)
from .segmentation import EssayFeatures

CONNECTORS = {
    "however", "moreover", "furthermore", "therefore", "consequently",
    "although", "whereas", "nevertheless", "firstly", "secondly",
    "finally", "in addition", "for example", "for instance", "in conclusion",
    "on the other hand", "as a result", "despite", "while",
}

VAGUE_WORDS = {"very", "really", "good", "bad", "nice", "thing", "things", "stuff", "a lot", "big"}

GRAMMAR_RULES: List[Tuple[re.Pattern[str], str, str, Severity]] = [
    (
        re.compile(r"\b(he|she|it)\s+(have|go|do|make|need|want|think|say|are|were)\b", re.I),
        "Subject-verb agreement mismatch with third-person singular subject.",
        "Use the singular third-person verb form (e.g., 'he has', 'it makes', 'she is').",
        Severity.HIGH,
    ),
    (
        re.compile(r"\b(people|students|children|governments|companies)\s+(is|was|has)\b", re.I),
        "Plural subject paired with a singular verb.",
        "Match plural nouns with plural verbs ('are', 'were', 'have').",
        Severity.HIGH,
    ),
    (
        re.compile(r"\b(although|though)\b[^.?!]{1,80}\bbut\b", re.I),
        "Redundant double conjunction ('although ... but').",
        "Keep either 'although' or 'but', never both in the same clause pair.",
        Severity.HIGH,
    ),
    (
        re.compile(r"\bbecause\b[^.?!]{1,80}\bso\b", re.I),
        "Redundant causal conjunction pair ('because ... so').",
        "Remove either 'because' or 'so' to maintain clean clause subordination.",
        Severity.HIGH,
    ),
    (
        re.compile(r"\b(more\s+better|more\s+easier|more\s+harder|most\s+best)\b", re.I),
        "Double comparative or superlative form.",
        "Use the single comparative/superlative ('better', 'easier', 'best').",
        Severity.MEDIUM,
    ),
    (
        re.compile(r"\bin\s+my\s+opinion,\s*i\s+think\b", re.I),
        "Redundant hedging ('In my opinion, I think').",
        "Choose one concise stance marker (e.g., 'In my view,' or 'I argue that').",
        Severity.LOW,
    ),
    (
        re.compile(r"\bthere\s+have\b", re.I),
        "Chinglish existential construction ('there have').",
        "Replace 'there have' with 'there are' or 'there is'.",
        Severity.HIGH,
    ),
]


class WritingAnalyzer:
    """Base interface for LLM-backed or deterministic local writing analyzers."""

    mode: str = "local_deterministic"

    def diagnose(
        self,
        exam_type: ExamType,
        prompt: str,
        essay: str,
        features: EssayFeatures,
        memory_context: Optional[Dict[str, object]] = None,
    ) -> RawModelDiagnosis:
        raise NotImplementedError


class LocalDeterministicAnalyzer(WritingAnalyzer):
    """
    Zero-API-key deterministic heuristic analyzer for reproducible offline demos & tests.
    Produces 100% sentence-grounded diagnostics with realistic rubric bands.
    """

    mode = "local_deterministic"

    def diagnose(
        self,
        exam_type: ExamType,
        prompt: str,
        essay: str,
        features: EssayFeatures,
        memory_context: Optional[Dict[str, object]] = None,
    ) -> RawModelDiagnosis:
        spec = get_rubric(exam_type)
        sentences = features.sentences
        lower_essay = essay.lower()

        issues: List[SentenceIssue] = []

        # 1. Grammar & clause pattern checks
        for idx, sent in enumerate(sentences):
            for pattern, explanation, fix_hint, sev in GRAMMAR_RULES:
                m = pattern.search(sent)
                if m:
                    issues.append(
                        SentenceIssue(
                            sentence_index=idx,
                            original_quote=m.group(0),
                            category=IssueCategory.GRAMMAR,
                            severity=sev,
                            explanation=explanation,
                            suggested_revision=fix_hint,
                        )
                    )
            # Run-on / overly long sentence check
            sent_words = re.findall(r"[A-Za-z]+", sent)
            if len(sent_words) >= 40 and sent.count(",") >= 3:
                snippet = " ".join(sent.split()[:10])
                issues.append(
                    SentenceIssue(
                        sentence_index=idx,
                        original_quote=snippet,
                        category=IssueCategory.COHERENCE,
                        severity=Severity.MEDIUM,
                        explanation=f"Long multi-clause sentence ({len(sent_words)} words) increases cognitive load.",
                        suggested_revision="Split into two focused sentences with an explicit logical connector.",
                    )
                )
            # Lowercase start mechanics
            if sent and sent[0].islower():
                first_tok = sent.split()[0]
                issues.append(
                    SentenceIssue(
                        sentence_index=idx,
                        original_quote=first_tok,
                        category=IssueCategory.MECHANICS,
                        severity=Severity.LOW,
                        explanation="Sentence begins with a lowercase letter.",
                        suggested_revision=first_tok.capitalize(),
                    )
                )
            # Vague high-frequency lexical repetition in the same sentence
            vague_hits = [w for w in re.findall(r"\b[a-z]+\b", sent.lower()) if w in VAGUE_WORDS]
            if len(vague_hits) >= 2:
                # Pick first exact match from sentence text for strict grounding
                m_vague = re.search(rf"\b{re.escape(vague_hits[0])}\b", sent, re.I)
                if m_vague:
                    issues.append(
                        SentenceIssue(
                            sentence_index=idx,
                            original_quote=m_vague.group(0),
                            category=IssueCategory.LEXICAL,
                            severity=Severity.MEDIUM,
                            explanation=f"Relies on generic vocabulary ({', '.join(sorted(set(vague_hits)))}) instead of precise academic phrasing.",
                            suggested_revision="Replace generic modifiers with domain-specific nouns/verbs (e.g., 'substantial', 'practical benefit').",
                        )
                    )

        # Prompt keyword overlap for Task Response signal
        prompt_terms = {
            w.lower()
            for w in re.findall(r"[A-Za-z]{4,}", prompt)
            if w.lower() not in {"that", "this", "with", "from", "have", "your", "should", "agree", "disagree", "extent", "what", "discuss", "both", "views", "give", "opinion"}
        }
        essay_terms = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", essay)}
        overlap = len(prompt_terms & essay_terms) / max(1, len(prompt_terms))

        connector_hits = sum(1 for c in CONNECTORS if c in lower_essay)
        high_grammar = sum(1 for i in issues if i.category == IssueCategory.GRAMMAR and i.severity == Severity.HIGH)
        med_issues = sum(1 for i in issues if i.severity == Severity.MEDIUM)

        # Normalized [0.35 .. 0.94] quality signals mapped onto each exam's rubric scale
        length_ratio = min(1.0, features.word_count / max(1, spec.recommended_min_words))
        underdev_penalty = 0.18 if features.word_count < int(spec.recommended_min_words * 0.5) else 0.0
        task_q = min(0.94, max(0.32, 0.38 + 0.34 * length_ratio + 0.22 * overlap - underdev_penalty))
        coh_q = min(0.94, max(0.36, 0.48 + 0.08 * min(4, connector_hits) + 0.06 * min(3, features.paragraph_count - 1) - 0.05 * sum(1 for i in issues if i.category == IssueCategory.COHERENCE) - underdev_penalty * 0.6))
        lex_q = min(0.94, max(0.38, 0.40 + 0.65 * min(0.75, features.unique_word_ratio) - 0.06 * sum(1 for i in issues if i.category == IssueCategory.LEXICAL) - underdev_penalty * 0.4))
        gram_q = min(0.94, max(0.36, 0.86 - 0.14 * high_grammar - 0.04 * med_issues + (0.04 if 14 <= features.avg_sentence_len <= 24 else 0.0) - underdev_penalty * 0.5))

        if features.word_count < int(spec.recommended_min_words * 0.6) and sentences:
            issues.append(
                SentenceIssue(
                    sentence_index=len(sentences) - 1,
                    original_quote=sentences[-1][:48],
                    category=IssueCategory.TASK,
                    severity=Severity.HIGH,
                    explanation=f"Underdeveloped response ({features.word_count} words vs. {spec.recommended_min_words}+ recommended).",
                    suggested_revision="Add one concrete example and a counter-argument/rebuttal paragraph.",
                )
            )

        qualities = [task_q, coh_q, lex_q, gram_q]
        rationales = [
            f"Word count {features.word_count} (recommended {spec.recommended_min_words}+) with {round(overlap*100)}% prompt keyword coverage.",
            f"Detected {features.paragraph_count} paragraph(s) and {connector_hits} discourse transition marker(s).",
            f"Lexical diversity ratio is {features.unique_word_ratio:.2f} across {features.word_count} words.",
            f"Average sentence length {features.avg_sentence_len:.1f} words with {high_grammar} high-severity grammar error(s) flagged.",
        ]

        dimensions: List[DimensionScore] = []
        for idx, dim_name in enumerate(spec.dimensions):
            score = round_to_step(qualities[idx] * spec.max_score, spec.step)
            score = max(0.0, min(spec.max_score, score))
            ev = [sentences[0][:80]] if sentences else []
            dimensions.append(
                DimensionScore(
                    dimension=dim_name,
                    score=score,
                    max_score=spec.max_score,
                    rationale=rationales[idx],
                    evidence_quotes=ev,
                )
            )

        strengths: List[str] = []
        if overlap >= 0.45:
            strengths.append("Stays clearly anchored to the core prompt topic.")
        if connector_hits >= 2:
            strengths.append("Uses explicit transition markers to signal argument progression.")
        if features.unique_word_ratio >= 0.58:
            strengths.append("Maintains solid lexical variety with limited word repetition.")
        if high_grammar == 0:
            strengths.append("No high-severity agreement or double-conjunction errors detected.")
        if not strengths:
            strengths.append("Communicates a recognizable stance that can be elevated with structural revision.")

        # Priority next step informed by issues & memory
        if high_grammar > 0:
            next_step = "Fix high-severity grammar patterns (subject-verb agreement / double conjunctions) before expanding vocabulary."
        elif features.word_count < spec.recommended_min_words:
            next_step = "Expand body paragraphs with specific evidence and clear topic sentences to meet target development depth."
        elif any(i.category == IssueCategory.LEXICAL for i in issues):
            next_step = "Replace generic modifiers ('very', 'good', 'things') with precise academic collocations."
        else:
            next_step = "Sharpen counter-argument nuance and vary complex clause openings to push into the top score band."

        confidence = 0.88 if features.word_count >= 32 else 0.62
        return RawModelDiagnosis(
            dimensions=dimensions,
            reported_overall=None,  # Deliberately let deterministic gate compute overall
            sentence_issues=issues,
            strengths=strengths,
            priority_next_step=next_step,
            confidence=confidence,
        )


class OpenAICompatibleLLMAnalyzer(WritingAnalyzer):
    """
    Production adapter for any OpenAI-compatible JSON endpoint (OpenAI / DeepSeek / Gemini OpenAI-compat).
    Enabled when LIGHTREAD_LLM_API_KEY is configured.
    """

    mode = "llm"

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_sec: float = 20.0,
    ) -> None:
        self.api_key = api_key or os.getenv("LIGHTREAD_LLM_API_KEY", "")
        self.base_url = (base_url or os.getenv("LIGHTREAD_LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = model or os.getenv("LIGHTREAD_LLM_MODEL", "gpt-4o-mini")
        self.timeout_sec = timeout_sec

    def _build_system_prompt(self, exam_type: ExamType) -> str:
        spec = get_rubric(exam_type)
        dims = ", ".join(spec.dimensions)
        return (
            "You are LightRead AI, a strict academic English writing examiner. "
            f"Evaluate using the {spec.display_name} rubric (max_score={spec.max_score}, step={spec.step}). "
            f"Required dimensions: [{dims}]. "
            "RULES: (1) Return ONLY valid JSON matching the requested schema. "
            "(2) Every sentence_issue MUST quote an exact substring from the numbered sentence at sentence_index; NEVER invent quotes. "
            "(3) Use explicit null when a revision is unnecessary. "
            "(4) Reason from evidence before assigning scores; do NOT inflate scores for length alone."
        )

    def diagnose(
        self,
        exam_type: ExamType,
        prompt: str,
        essay: str,
        features: EssayFeatures,
        memory_context: Optional[Dict[str, object]] = None,
    ) -> RawModelDiagnosis:
        numbered = "\n".join(f"[{i}] {s}" for i, s in enumerate(features.sentences))
        user_payload = {
            "exam_type": exam_type.value,
            "prompt": prompt,
            "numbered_sentences": numbered,
            "learner_memory_summary": memory_context or {},
            "required_output_schema": RawModelDiagnosis.model_json_schema(),
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": self._build_system_prompt(exam_type)},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
        }
        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=body)
            resp.raise_for_status()
            raw_content = resp.json()["choices"][0]["message"]["content"]
        return RawModelDiagnosis.model_validate_json(raw_content)


def build_targeted_drills(
    issues: List[SentenceIssue],
    sentences: List[str],
    reflection: Optional[MemoryReflection] = None,
) -> List[TargetedDrill]:
    """Generate actionable Practice drills anchored directly to top detected weaknesses."""
    drills: List[TargetedDrill] = []
    counts = Counter(i.category for i in issues)

    # Prioritize recurring weaknesses from long-term memory if present
    recurring_set = set(reflection.recurring_weaknesses) if reflection else set()
    ordered_cats = sorted(
        counts.keys(),
        key=lambda c: (0 if c.value in recurring_set else 1, -counts[c]),
    )

    templates: Dict[IssueCategory, Tuple[str, str, str, str]] = {
        IssueCategory.GRAMMAR: (
            "Clause & Agreement Repair Drill",
            "Rewrite the flagged sentence below fixing verb agreement or redundant conjunctions without changing your intended argument.",
            "Single subordination + matched subject-verb agreement",
            "Although remote work reduces commuting time, it requires clear asynchronous documentation.",
        ),
        IssueCategory.LEXICAL: (
            "Academic Precision Upgrade",
            "Replace vague words ('very', 'good', 'things') in the sentence below with specific verbs and collocations.",
            "Precise verb + domain noun collocation",
            "Targeted feedback accelerates measurable improvement in writing clarity.",
        ),
        IssueCategory.COHERENCE: (
            "Sentence Splitting & Logical Flow",
            "Split the overly dense sentence into two clear claims linked by an explicit discourse marker ('However', 'Consequently').",
            "Claim sentence + transition marker + supporting evidence",
            "Public transit cuts urban emissions. Consequently, municipalities should prioritize reliable rail links.",
        ),
        IssueCategory.TASK: (
            "PEEL Paragraph Expansion",
            "Expand your underdeveloped argument using Point → Explanation → Concrete Example → Link back to prompt.",
            "Point + Explanation + Example + Link (60–80 words)",
            "Online feedback platforms democratize mentoring. For example, learners outside major cities can iterate on essays daily rather than waiting weeks.",
        ),
        IssueCategory.MECHANICS: (
            "Editing & Proofreading Checklist",
            "Audit sentence capitalization and punctuation across your final draft before submission.",
            "Capitalized sentence openings + clean punctuation",
            "Consistent proofreading eliminates avoidable mechanical deductions.",
        ),
    }

    for cat in ordered_cats[:2]:
        first_issue = next((i for i in issues if i.category == cat), None)
        src_sent = sentences[first_issue.sentence_index] if (first_issue and first_issue.sentence_index < len(sentences)) else None
        title, instr, pattern, model_ex = templates[cat]
        if cat.value in recurring_set:
            title = f"[Recurring Focus] {title}"
        drills.append(
            TargetedDrill(
                focus_category=cat,
                title=title,
                instruction=instr,
                source_sentence=src_sent,
                target_pattern=pattern,
                example_model=model_ex,
            )
        )

    if not drills:
        drills.append(
            TargetedDrill(
                focus_category=IssueCategory.COHERENCE,
                title="Counter-Argument Concession Drill",
                instruction="Add a 2-sentence concession paragraph acknowledging an opposing view before refuting it.",
                source_sentence=sentences[0] if sentences else None,
                target_pattern="While critics argue X, evidence indicates Y.",
                example_model="While critics contend that AI tools weaken independent thinking, structured rubric feedback actually prompts deeper self-revision.",
            )
        )
    return drills


def get_default_analyzer() -> WritingAnalyzer:
    if os.getenv("LIGHTREAD_LLM_API_KEY"):
        return OpenAICompatibleLLMAnalyzer()
    return LocalDeterministicAnalyzer()
