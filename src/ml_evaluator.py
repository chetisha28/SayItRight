"""Closed-loop ML Speech Evaluation & TensorTonic Findings Formatter (Track B).

Provides zero-dependency implementations of:
- Word Error Rate (WER) and Character Error Rate (CER)
- Phonetic similarity (Soundex + normalized edit similarity)
- Critical entity preservation (numbers, amounts, codes, dates)
- Self-correction retry trigger and TensorTonic Findings formatter
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

_PUNCT_CLEAN_RE = re.compile(r"[^\w\s]", re.UNICODE)
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")


def normalize_for_scoring(text: str) -> str:
    """Lowercase and strip punctuation/extra spaces for fair WER/CER comparison."""
    cleaned = _PUNCT_CLEAN_RE.sub(" ", text.lower())
    return " ".join(cleaned.split())


def levenshtein_distance(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Compute Levenshtein edit distance over any indexable sequence (words or chars)."""
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n

    prev = list(range(m + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr = [i]
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[m]


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate = edits / len(reference_words)."""
    ref_words = normalize_for_scoring(reference).split()
    hyp_words = normalize_for_scoring(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    edits = levenshtein_distance(ref_words, hyp_words)
    return float(edits / len(ref_words))


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate over normalized text."""
    ref_chars = list(normalize_for_scoring(reference))
    hyp_chars = list(normalize_for_scoring(hypothesis))
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0
    edits = levenshtein_distance(ref_chars, hyp_chars)
    return float(edits / len(ref_chars))


def soundex(word: str) -> str:
    """Compute American Soundex code (4 chars) for phonetic matching of names/terms."""
    letters = "".join(ch for ch in word.upper() if "A" <= ch <= "Z")
    if not letters:
        return "0000"

    mapping = {
        **dict.fromkeys("BFPV", "1"),
        **dict.fromkeys("CGJKQSXZ", "2"),
        **dict.fromkeys("DT", "3"),
        "L": "4",
        **dict.fromkeys("MN", "5"),
        "R": "6",
    }
    first = letters[0]
    encoded: list[str] = []
    prev_code = mapping.get(first, "")
    for ch in letters[1:]:
        code = mapping.get(ch, "")
        if code and code != prev_code:
            encoded.append(code)
        prev_code = code if ch not in "HW" else prev_code
    return (first + "".join(encoded) + "000")[:4]


def phonetic_similarity(word_a: str, word_b: str) -> float:
    """Score phonetic closeness in [0, 1] combining Soundex match and char similarity."""
    a = normalize_for_scoring(word_a)
    b = normalize_for_scoring(word_b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0

    max_len = max(len(a), len(b))
    char_sim = 1.0 - (levenshtein_distance(list(a), list(b)) / max_len)
    sx_bonus = 1.0 if soundex(a) == soundex(b) else 0.0
    return float(0.65 * char_sim + 0.35 * sx_bonus)


def _canonical_digits(text: str) -> str:
    return re.sub(r"[\s,.-]", "", text)


_ONES = {
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}


def _spoken_numbers_to_compact(text: str) -> str:
    """Convert basic spoken numbers/decimals (e.g., 'twenty three point four nine' or '$12 and 49 cents') to compact digits."""
    pre = re.sub(r"\$?\s*(\d+)\s+and\s+(\d{1,2})\s+cents?\b", lambda m: f"{m.group(1)}{int(m.group(2)):02d}", text.lower())
    pre = re.sub(r"₹?\s*(\d+)\s+and\s+(\d{1,2})\s+paise?\b", lambda m: f"{m.group(1)}{int(m.group(2)):02d}", pre)
    tokens = normalize_for_scoring(pre).split()
    out: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in _TENS:
            val = _TENS[tok]
            if i + 1 < len(tokens) and tokens[i + 1] in _ONES and _ONES[tokens[i + 1]] < 10:
                val += _ONES[tokens[i + 1]]
                i += 1
            out.append(str(val))
        elif tok in _ONES:
            out.append(str(_ONES[tok]))
        elif tok == "point":
            out.append(".")
        else:
            out.append(tok)
        i += 1
    return _canonical_digits("".join(out))


def compute_entity_preservation(
    expected_entities: Sequence[str],
    stt_transcript: str,
) -> tuple[float, list[str]]:
    """Check what fraction of critical entities appear intact in STT output.

    Returns (preservation_score_in_0_1, list_of_failed_entities).
    """
    if not expected_entities:
        return 1.0, []

    norm_hyp = normalize_for_scoring(stt_transcript)
    compact_hyp = _canonical_digits(norm_hyp)
    spoken_hyp = _spoken_numbers_to_compact(stt_transcript)
    failed: list[str] = []

    for ent in expected_entities:
        norm_ent = normalize_for_scoring(ent)
        compact_ent = _canonical_digits(norm_ent)
        if (
            norm_ent in norm_hyp
            or (compact_ent and (compact_ent in compact_hyp or compact_ent in spoken_hyp))
        ):
            continue
        failed.append(ent)

    preserved = len(expected_entities) - len(failed)
    return float(preserved / len(expected_entities)), failed


def canonicalize_for_wer(text: str) -> str:
    """Bridge ASR inverse-text-normalization differences (e.g., '$40.70' vs 'forty dollars and seventy cents')."""
    s = text.lower()
    s = re.sub(r"\$\s*(\d[\d,]*(?:\.\d+)?)", r"\1 dollars", s)
    s = re.sub(r"₹\s*(\d[\d,]*(?:\.\d+)?)", r"\1 rupees", s)
    s = s.replace("%", " percent ")
    s = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", r"\1", s)
    s = re.sub(r"(\d),(\d)", r"\1\2", s)
    s = re.sub(r"(\d)\.(\d)", r"\1dot\2", s)

    tokens = normalize_for_scoring(s).split()
    out: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in _TENS:
            val = _TENS[tok]
            if i + 1 < len(tokens) and tokens[i + 1] in _ONES and _ONES[tokens[i + 1]] < 10:
                val += _ONES[tokens[i + 1]]
                i += 1
            out.append(str(val))
        elif tok in _ONES and not (out and out[-1] == "dot"):
            out.append(str(_ONES[tok]))
        elif tok == "point" and out and out[-1].isdigit():
            frac_parts: list[str] = []
            j = i + 1
            while j < len(tokens) and tokens[j] in _ONES and _ONES[tokens[j]] < 10:
                frac_parts.append(str(_ONES[tokens[j]]))
                j += 1
            if frac_parts:
                out[-1] = f"{out[-1]}dot{''.join(frac_parts)}"
                i = j - 1
            else:
                out.append(tok)
        else:
            out.append(tok)
        i += 1

    merged: list[str] = []
    for tok in out:
        if len(tok) == 1 and tok.isdigit() and merged and merged[-1].isdigit():
            merged[-1] += tok
        else:
            merged.append(tok)
    joined = " ".join(merged)
    joined = re.sub(
        r"\b(\d+)\s+(?:dollars?\s+)?and\s+(\d{1,2})\s+cents?\b",
        lambda m: f"{m.group(1)}dot{int(m.group(2)):02d} dollars",
        joined,
    )
    joined = re.sub(
        r"\b(\d+)\s+(?:rupees?\s+)?and\s+(\d{1,2})\s+paise?\b",
        lambda m: f"{m.group(1)}dot{int(m.group(2)):02d} rupees",
        joined,
    )
    return joined


@dataclass(frozen=True)
class EvaluationResult:
    """Complete closed-loop quality report for one TTS -> STT round trip."""

    wer: float
    cer: float
    entity_preservation: float
    failed_entities: list[str]
    needs_retry: bool
    normalized_wer: float = 0.0


def evaluate_tts_roundtrip(
    expected_spoken: str,
    stt_transcript: str,
    expected_entities: Sequence[str] = (),
    wer_retry_threshold: float = 0.35,
) -> EvaluationResult:
    """Evaluate a synthesized audio transcript against expected spoken output."""
    wer = compute_wer(expected_spoken, stt_transcript)
    cer = compute_cer(expected_spoken, stt_transcript)
    norm_wer = compute_wer(canonicalize_for_wer(expected_spoken), canonicalize_for_wer(stt_transcript))
    entity_score, failed = compute_entity_preservation(expected_entities, stt_transcript)
    needs_retry = bool(failed) or (norm_wer > wer_retry_threshold)
    return EvaluationResult(
        wer=wer,
        cer=cer,
        entity_preservation=entity_score,
        failed_entities=failed,
        needs_retry=needs_retry,
        normalized_wer=norm_wer,
    )


def format_tensortonic_finding(
    what_you_sent: str,
    session_id: str,
    what_you_expected: str,
    what_came_out: str,
    workaround: str = "",
) -> dict[str, str]:
    """Format one failure row to match TensorTonic's 5-field Findings submission tab."""
    return {
        "What you sent": what_you_sent,
        "Gradium session ID": session_id,
        "What you expected": what_you_expected,
        "What came out": what_came_out,
        "Workaround (optional)": workaround,
    }
