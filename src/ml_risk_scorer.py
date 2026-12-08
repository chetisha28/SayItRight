"""ML Token TTS-Failure Risk Scorer and Track A Integration Contract (Track B).

Identifies which tokens in a passage are most likely to be mispronounced or
misread by a raw TTS model (numbers, acronyms, diacritic names, math symbols,
code identifiers, dates/IDs) and scores them using a trained Logistic Regression model.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.ml_domain_classifier import DomainClassifier, DomainPrediction

# Preserves code/ID/math/currency spans cleanly as single inspectable tokens
_TOKEN_RE = re.compile(
    r"""
    https?://\S+
    | [A-Za-z0-9_./:-]*::[A-Za-z0-9_./:-]+
    | [+-]?[$₹€£]?\d[\d,]*(?:\.\d+)?%?
    | [A-Za-z0-9]+(?:[/-][A-Za-z0-9]+)+
    | \w+(?:\.\w+)*
    | [^\s\w]+
    """,
    re.VERBOSE | re.UNICODE,
)

_MATH_CHARS = set("θβελημγταΔℝ∈≪±→√∑≤≥‖²¹⁰×÷½⅓¼°~≈≠∞")
_CODE_PUNCT_RE = re.compile(r"(_|::|->|--|\(\)|\{\}|\[\]|/[a-zA-Z0-9_]+/)")
_CURRENCY_RE = re.compile(r"[$₹€£]")
_DATE_OR_TIME_RE = re.compile(r"^\d{1,4}[/:]\d{1,2}(?:[/:]\d{2,4})?$")
_ABBREV_DOT_RE = re.compile(r"^(?:[A-Za-z]{1,5}\.|[A-Za-z]\.(?:[A-Za-z]\.)+)$")

RISK_FEATURE_NAMES: tuple[str, ...] = (
    "digit_ratio",
    "is_all_caps",
    "has_alnum_mix",
    "has_diacritic",
    "has_math_or_greek",
    "has_code_punct",
    "has_currency",
    "is_date_or_time",
    "has_internal_caps",
    "is_abbrev_dot",
    "length_norm",
)

# Curated token risk examples (label 1 = risky for raw TTS, 0 = safe plain word)
_DEFAULT_TOKEN_RISK_SAMPLES: tuple[tuple[str, int], ...] = (
    ("the", 0), ("statement", 0), ("account", 0), ("confirmed", 0), ("morning", 0),
    ("chapter", 0), ("lighthouse", 0), ("daughter", 0), ("yesterday", 0), ("honest", 0),
    ("answer", 0), ("original", 0), ("paper", 0), ("completely", 0), ("outside", 0),
    ("before", 0), ("always", 0), ("tablet", 0), ("daily", 0), ("checked", 0),
    ("passengers", 0), ("driver", 0), ("reminder", 0), ("podcast", 0), ("between", 0),
    ("4471", 1), ("23.49", 1), ("4,850.00", 1), ("$40.70", 1), ("8.625%", 1),
    ("INV-2026-00417", 1), ("50200012345678", 1), ("0x7F3A-2026", 1), ("6XK9QZ", 1),
    ("BID", 1), ("qHS", 1), ("NKDA", 1), ("DR", 1), ("CR", 1), ("ACH", 1), ("APR", 1),
    ("Dr.", 1), ("ph.", 1), ("Okonkwo-Hernández", 1), ("Nguyễn", 1), ("Łódź", 1),
    ("Ødegaard", 1), ("Szczęsny", 1), ("12/12/2026", 1), ("08:30", 1), ("23:59", 1),
    ("kv_cache_append", 1), ("test_rope.py::test_rotary_half", 1), ("/v1/tts/stream", 1),
    ("TextEncoder", 1), ("FlashAttention-2", 1), ("ℝ^{n×d_k}", 1), ("β₁", 1),
    ("34.7±0.3", 1), ("1.84B", 1), ("70,553,706,496", 1), ("2½", 1), ("98.6°F", 1),
)


def tokenize_for_risk(text: str) -> list[str]:
    """Split text into meaningful tokens while preserving IDs, decimals, and code spans."""
    # Re-join hyphenated compounds like Okonkwo-Hernández or INV-2026-00417 cleanly
    raw_matches = re.findall(r"\S+", text)
    tokens: list[str] = []
    for chunk in raw_matches:
        stripped = chunk.strip(",;\"'()[]{}")
        if stripped:
            tokens.append(stripped)
        elif chunk:
            tokens.append(chunk)
    return tokens


def extract_token_features(token: str) -> tuple[np.ndarray, list[str]]:
    """Extract 11 interpretable ML features and human-readable trigger reasons for a token."""
    clean = token.rstrip(".,;:!?")
    length = max(len(clean), 1)
    letters = [ch for ch in clean if ch.isalpha()]
    digits = [ch for ch in clean if ch.isdigit()]

    digit_ratio = len(digits) / length
    is_all_caps = float(len(clean) >= 2 and len(letters) >= 2 and all(ch.isupper() for ch in letters))
    has_alnum_mix = float(bool(letters) and bool(digits))
    has_diacritic = float(any(ord(ch) > 127 and unicodedata.category(ch).startswith("L") for ch in clean))
    has_math_or_greek = float(any(ch in _MATH_CHARS or "\u0370" <= ch <= "\u03ff" for ch in clean))
    has_code_punct = float(bool(_CODE_PUNCT_RE.search(clean)) or (clean.count("/") >= 2) or (clean.startswith("--")))
    has_currency = float(bool(_CURRENCY_RE.search(clean)))
    is_date_or_time = float(bool(_DATE_OR_TIME_RE.match(clean)))
    has_internal_caps = float(
        len(letters) >= 3 and any(ch.isupper() for ch in clean[1:]) and any(ch.islower() for ch in clean)
    )
    is_abbrev_dot = float(bool(_ABBREV_DOT_RE.match(token)))
    length_norm = min(len(clean), 24) / 24.0

    reasons: list[str] = []
    if digit_ratio > 0:
        reasons.append("numeric_digits")
    if is_all_caps:
        reasons.append("all_caps_abbrev")
    if has_alnum_mix:
        reasons.append("alphanumeric_code")
    if has_diacritic:
        reasons.append("unicode_diacritic")
    if has_math_or_greek:
        reasons.append("math_or_greek_symbol")
    if has_code_punct:
        reasons.append("code_or_path_syntax")
    if has_currency:
        reasons.append("currency_symbol")
    if is_date_or_time:
        reasons.append("date_or_time_format")
    if has_internal_caps:
        reasons.append("mixed_case_identifier")
    if is_abbrev_dot:
        reasons.append("dotted_abbreviation")

    vec = np.array(
        [
            digit_ratio,
            is_all_caps,
            has_alnum_mix,
            has_diacritic,
            has_math_or_greek,
            has_code_punct,
            has_currency,
            is_date_or_time,
            has_internal_caps,
            is_abbrev_dot,
            length_norm,
        ],
        dtype=np.float64,
    )
    return vec, reasons


@dataclass(frozen=True)
class TokenRisk:
    """Risk assessment for a single token in a passage."""

    token: str
    risk_score: float
    risk_level: str
    reasons: list[str]
    context_window: str


@dataclass(frozen=True)
class MLAnalysisResult:
    """Contract passed from Track B (ML) to Track A (NLP + RAG)."""

    text: str
    domain_prediction: DomainPrediction
    token_risks: list[TokenRisk]
    high_risk_tokens: list[TokenRisk]
    medium_risk_tokens: list[TokenRisk]
    overall_risk_score: float


class TokenRiskScorer:
    """Supervised LogisticRegression scorer predicting TTS mispronunciation risk."""

    def __init__(self, high_threshold: float = 0.65, medium_threshold: float = 0.40) -> None:
        self.high_threshold = high_threshold
        self.medium_threshold = medium_threshold
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=2.0, max_iter=500, class_weight="balanced", random_state=42)
        self.is_fitted = False

    def fit(self, labeled_tokens: Sequence[tuple[str, int]] | None = None) -> "TokenRiskScorer":
        samples = labeled_tokens if labeled_tokens is not None else _DEFAULT_TOKEN_RISK_SAMPLES
        X = np.vstack([extract_token_features(tok)[0] for tok, _ in samples])
        y = np.array([label for _, label in samples], dtype=np.int64)
        X_scaled = self.scaler.fit_transform(X)
        self.clf.fit(X_scaled, y)
        self.is_fitted = True
        return self

    def feature_importance(self) -> list[tuple[str, float]]:
        """Return learned feature weights sorted by absolute magnitude for interpretability."""
        if not self.is_fitted:
            raise RuntimeError("TokenRiskScorer must be fitted first.")
        coefs = self.clf.coef_[0]
        return sorted(zip(RISK_FEATURE_NAMES, [float(c) for c in coefs]), key=lambda x: abs(x[1]), reverse=True)

    def score_token(self, token: str, context_window: str = "") -> TokenRisk:
        if not self.is_fitted:
            self.fit()

        vec, reasons = extract_token_features(token)
        # Pure punctuation-only tokens that lack math/currency/code signals are low risk
        if not reasons and not any(ch.isalnum() for ch in token):
            return TokenRisk(token=token, risk_score=0.05, risk_level="low", reasons=[], context_window=context_window)

        vec_scaled = self.scaler.transform(vec.reshape(1, -1))
        prob = float(self.clf.predict_proba(vec_scaled)[0, 1])

        if prob >= self.high_threshold:
            level = "high"
        elif prob >= self.medium_threshold:
            level = "medium"
        else:
            level = "low"

        return TokenRisk(
            token=token,
            risk_score=prob,
            risk_level=level,
            reasons=reasons,
            context_window=context_window,
        )

    def score_passage(self, text: str, window_size: int = 3) -> list[TokenRisk]:
        tokens = tokenize_for_risk(text)
        results: list[TokenRisk] = []
        for idx, tok in enumerate(tokens):
            start = max(0, idx - window_size)
            end = min(len(tokens), idx + window_size + 1)
            window = " ".join(tokens[start:end])
            results.append(self.score_token(tok, context_window=window))
        return results


def analyze_passage_ml(
    text: str,
    domain_classifier: DomainClassifier,
    risk_scorer: TokenRiskScorer,
) -> MLAnalysisResult:
    """Run full Track B ML analysis (Domain + Token Risks) ready for Track A NLP/RAG."""
    domain_pred = domain_classifier.predict(text)
    token_risks = risk_scorer.score_passage(text)
    high_risk = [t for t in token_risks if t.risk_level == "high"]
    medium_risk = [t for t in token_risks if t.risk_level == "medium"]

    if not token_risks:
        overall = 0.0
    else:
        top_scores = sorted((t.risk_score for t in token_risks), reverse=True)[:5]
        overall = float(np.mean(top_scores))

    return MLAnalysisResult(
        text=text,
        domain_prediction=domain_pred,
        token_risks=token_risks,
        high_risk_tokens=high_risk,
        medium_risk_tokens=medium_risk,
        overall_risk_score=overall,
    )
