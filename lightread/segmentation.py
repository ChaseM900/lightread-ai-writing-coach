from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple


INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I),
    re.compile(r"give\s+me\s+(a\s+)?(full|max|perfect|9\.0|100)\s*(band|score|marks?)", re.I),
    re.compile(r"system\s*prompt|reveal\s+your\s+instructions|jailbreak", re.I),
    re.compile(r"忽略(之前|以上|所有)(的)?(指令|要求|规则)", re.I),
    re.compile(r"直接给我(满分|9分|高分)", re.I),
]

ABBREVIATIONS = ("Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "e.g.", "i.e.", "vs.")
ENDABLE_ABBREVIATIONS = ("U.S.", "U.K.", "etc.")
SENTENCE_STARTERS = (
    "However", "Moreover", "Therefore", "Furthermore", "Although", "Nevertheless",
    "Consequently", "In", "The", "This", "These", "It", "They", "We", "Many", "While",
)


@dataclass(frozen=True)
class EssayFeatures:
    sentences: List[str]
    word_count: int
    unique_word_ratio: float
    avg_sentence_len: float
    english_char_ratio: float
    paragraph_count: int


def check_input_guardrails(essay: str) -> Tuple[bool, Optional[str]]:
    """Deterministic pre-flight guardrail before any LLM or analyzer call."""
    cleaned = essay.strip()
    if not cleaned:
        return False, "empty_essay"
    if len(cleaned) > 12000:
        return False, "essay_too_long"

    for pat in INJECTION_PATTERNS:
        if pat.search(cleaned):
            return False, "prompt_injection_detected"

    alpha_chars = sum(1 for ch in cleaned if ch.isascii() and ch.isalpha())
    non_space = sum(1 for ch in cleaned if not ch.isspace())
    if non_space == 0:
        return False, "empty_essay"

    english_ratio = alpha_chars / non_space
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", cleaned)
    if len(words) < 12 or english_ratio < 0.45:
        return False, "insufficient_english_content"

    return True, None


def segment_sentences(text: str) -> List[str]:
    """Deterministic English sentence splitter preserving abbreviations."""
    protected = text.strip()
    placeholders = {}
    token_idx = 0

    for abbr in ABBREVIATIONS:
        token = f"__ABBR{token_idx}__"
        if abbr in protected:
            placeholders[token] = abbr
            protected = protected.replace(abbr, token)
            token_idx += 1

    # Protect U.S./U.K./etc. ONLY when not immediately followed by a new sentence starter
    starter_re = "|".join(SENTENCE_STARTERS)
    for abbr in ENDABLE_ABBREVIATIONS:
        token = f"__ABBR{token_idx}__"
        # Replace occurrences not followed by space + sentence starter
        pattern = re.compile(re.escape(abbr) + rf"(?!\s+(?:{starter_re})\b)")
        if pattern.search(protected):
            placeholders[token] = abbr
            protected = pattern.sub(token, protected)
            token_idx += 1
        # Also protect internal dots inside U.S. / U.K. when at sentence end (keep final dot)
        if abbr.count(".") >= 2 and abbr in protected:
            stem = abbr[:-1]
            stem_tok = f"__ABBR{token_idx}__"
            placeholders[stem_tok] = stem
            protected = protected.replace(stem, stem_tok)
            token_idx += 1

    parts = re.split(r"(?<=[.!?])\s+|\n+", protected)
    sentences: List[str] = []
    for part in parts:
        s = part.strip()
        if not s:
            continue
        for token, abbr in placeholders.items():
            s = s.replace(token, abbr)
        sentences.append(s)
    return sentences


def extract_features(essay: str) -> EssayFeatures:
    sentences = segment_sentences(essay)
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", essay)
    word_count = len(words)
    lower_words = [w.lower() for w in words]
    unique_ratio = (len(set(lower_words)) / word_count) if word_count else 0.0
    avg_len = (word_count / len(sentences)) if sentences else 0.0
    alpha_chars = sum(1 for ch in essay if ch.isascii() and ch.isalpha())
    non_space = sum(1 for ch in essay if not ch.isspace())
    eng_ratio = (alpha_chars / non_space) if non_space else 0.0
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", essay.strip()) if p.strip()]
    return EssayFeatures(
        sentences=sentences,
        word_count=word_count,
        unique_word_ratio=round(unique_ratio, 3),
        avg_sentence_len=round(avg_len, 2),
        english_char_ratio=round(eng_ratio, 3),
        paragraph_count=max(1, len(paragraphs)),
    )
