"""Supervised ML Domain Classifier for SayItRight (Track B).

Classifies incoming text into domain categories (finance_bank, medical_rx,
travel_booking, names_places, math_ml_paper, code_cli_api, general_mixed)
using word/char TF-IDF features plus handcrafted domain signal features.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate as sk_cross_validate, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

DOMAINS = (
    "finance_bank",
    "medical_rx",
    "travel_booking",
    "names_places",
    "math_ml_paper",
    "code_cli_api",
    "general_mixed",
)

_FINANCE_RE = re.compile(
    r"(\$|\₹|€|\b(?:USD|INR|EUR|DR|CR|APR|EPS|YoY|QoQ|ACH|NEFT|Invoice|Subtotal|balance)\b)",
    re.IGNORECASE,
)
_MEDICAL_RE = re.compile(
    r"\b(?:Rx|mg|mcg|BID|TID|qHS|qAM|PO|nocte|NKDA|DEA|INR|MBBS|MD|tablet|capsule|pharmacy|dental|ointment|topical|clinic|fasting)\b",
    re.IGNORECASE,
)
_TRAVEL_RE = re.compile(
    r"\b(?:Flight|Train|Confirmation|check-in|check-out|ETA|ETD|dep|arr|seat|gate|PNR|CET|PST|IST|NOC|POC|nights|ferry|cabin|airport|terminal|pickup|dropoff|boarding|reservation)\b",
    re.IGNORECASE,
)
_MATH_RE = re.compile(
    r"[θβελημγταΔℝ∈≪±→√∑≤≥‖²¹⁰]|\b(?:softmax|AdamW|LoRA|FLOPs|MMLU|BLEU|epochs)\b"
)
_CODE_RE = re.compile(
    r"(?:def\s+\w+|async\s+def|self\.|::|->|[a-z]+_[a-z0-9_]+|/[a-z0-9_]+/[a-z0-9_./-]+|\{[^}]+\}|\b(?:pip|pytest|torchrun|CUDA|TRITON|POST|GET|PUT|DELETE|JSON|docker|uvicorn|req/min|backoff)\b|`[^`]+`)"
)
_DIALOGUE_RE = re.compile(r'("[^"]+"|\b(?:Chapter|Episode|said|replied|podcast|recipe|OTP|Coordinates)\b)')


def _count_diacritics(text: str) -> int:
    """Count non-ASCII alphabetic characters (e.g., Nguyễn, Łódź, Ødegaard)."""
    return sum(1 for ch in text if ord(ch) > 127 and unicodedata.category(ch).startswith("L"))


class DomainSignalExtractor(BaseEstimator, TransformerMixin):
    """Extract interpretable numeric domain signals from raw text."""

    feature_names: tuple[str, ...] = (
        "digit_ratio",
        "finance_hits",
        "medical_hits",
        "travel_hits",
        "math_hits",
        "code_hits",
        "diacritic_ratio",
        "titlecase_ratio",
        "newline_count",
        "dialogue_hits",
    )

    def fit(self, X: Sequence[str], y: object = None) -> "DomainSignalExtractor":
        return self

    def transform(self, X: Sequence[str]) -> np.ndarray:
        rows = [self._extract_row(text) for text in X]
        return np.asarray(rows, dtype=np.float64)

    @staticmethod
    def _extract_row(text: str) -> list[float]:
        length = max(len(text), 1)
        words = text.split()
        word_count = max(len(words), 1)

        digit_ratio = sum(ch.isdigit() for ch in text) / length
        finance_hits = len(_FINANCE_RE.findall(text)) / word_count
        medical_hits = len(_MEDICAL_RE.findall(text)) / word_count
        travel_hits = len(_TRAVEL_RE.findall(text)) / word_count
        math_hits = len(_MATH_RE.findall(text)) / word_count
        code_hits = len(_CODE_RE.findall(text)) / word_count
        diacritic_ratio = _count_diacritics(text) / length
        titlecase_ratio = sum(1 for w in words if len(w) > 1 and w[0].isupper() and any(c.islower() for c in w[1:])) / word_count
        newline_count = float(text.count("\n"))
        dialogue_hits = len(_DIALOGUE_RE.findall(text)) / word_count

        return [
            digit_ratio,
            finance_hits,
            medical_hits,
            travel_hits,
            math_hits,
            code_hits,
            diacritic_ratio,
            titlecase_ratio,
            newline_count,
            dialogue_hits,
        ]


@dataclass(frozen=True)
class DomainPrediction:
    """Prediction output from DomainClassifier."""

    domain: str
    confidence: float
    top_k: list[tuple[str, float]]


def load_domain_dataset(path: str | Path) -> tuple[list[str], list[str]]:
    """Load labeled JSONL examples with 'text' and 'domain' keys."""
    texts: list[str] = []
    labels: list[str] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            texts.append(row["text"])
            labels.append(row["domain"])
    return texts, labels


def build_domain_pipeline(random_state: int = 42) -> Pipeline:
    """Create a scikit-learn Pipeline combining TF-IDF + domain signal features."""
    features = FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    lowercase=True,
                    sublinear_tf=True,
                    min_df=1,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    lowercase=False,
                    sublinear_tf=True,
                    min_df=2,
                ),
            ),
            (
                "domain_signals",
                Pipeline(
                    [
                        ("extractor", DomainSignalExtractor()),
                        ("scaler", StandardScaler()),
                    ]
                ),
            ),
        ]
    )

    return Pipeline(
        [
            ("features", features),
            (
                "clf",
                LogisticRegression(
                    C=2.5,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )


class DomainClassifier:
    """Wrapper around the scikit-learn domain pipeline with eval and persistence."""

    def __init__(self, random_state: int = 42) -> None:
        self.pipeline = build_domain_pipeline(random_state=random_state)
        self.is_fitted = False

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "DomainClassifier":
        with threadpool_limits(limits=1):
            self.pipeline.fit(texts, labels)
        self.is_fitted = True
        return self

    def cross_validate(self, texts: Sequence[str], labels: Sequence[str], cv: int = 5) -> dict[str, object]:
        """Run stratified k-fold cross-validation and return mean/std F1 and accuracy."""
        splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        with threadpool_limits(limits=1):
            scores = sk_cross_validate(
                self.pipeline,
                texts,
                labels,
                cv=splitter,
                scoring=("accuracy", "f1_macro"),
            )
        acc_scores = scores["test_accuracy"]
        f1_scores = scores["test_f1_macro"]
        return {
            "cv_folds": cv,
            "accuracy_mean": float(np.mean(acc_scores)),
            "accuracy_std": float(np.std(acc_scores)),
            "macro_f1_mean": float(np.mean(f1_scores)),
            "macro_f1_std": float(np.std(f1_scores)),
        }

    def evaluate_holdout(
        self,
        texts: Sequence[str],
        labels: Sequence[str],
        test_size: float = 0.25,
        random_state: int = 42,
    ) -> dict[str, object]:
        """Split data into train/validation, evaluate metrics, then refit on all data."""
        X_tr, X_val, y_tr, y_val = train_test_split(
            texts,
            labels,
            test_size=test_size,
            stratify=labels,
            random_state=random_state,
        )
        eval_pipe = build_domain_pipeline(random_state=random_state)
        with threadpool_limits(limits=1):
            eval_pipe.fit(X_tr, y_tr)
            preds = eval_pipe.predict(X_val)

        classes = list(eval_pipe.classes_)
        report = {
            "accuracy": float(accuracy_score(y_val, preds)),
            "macro_f1": float(f1_score(y_val, preds, average="macro")),
            "labels": classes,
            "confusion_matrix": confusion_matrix(y_val, preds, labels=classes).tolist(),
            "classification_report": classification_report(y_val, preds, digits=3),
            "y_val": list(y_val),
            "y_pred": list(preds),
        }
        self.fit(texts, labels)
        return report

    def predict(self, text: str, top_k: int = 3) -> DomainPrediction:
        """Predict the primary domain and top-k class probabilities for one passage."""
        if not self.is_fitted:
            raise RuntimeError("DomainClassifier must be fitted before calling predict().")

        probs = self.pipeline.predict_proba([text])[0]
        classes = list(self.pipeline.classes_)
        ranked = sorted(zip(classes, probs), key=lambda item: item[1], reverse=True)
        top_items = [(label, float(score)) for label, score in ranked[:top_k]]
        return DomainPrediction(
            domain=top_items[0][0],
            confidence=top_items[0][1],
            top_k=top_items,
        )

    def predict_batch(self, texts: Iterable[str], top_k: int = 3) -> list[DomainPrediction]:
        return [self.predict(text, top_k=top_k) for text in texts]

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "DomainClassifier":
        obj = cls()
        obj.pipeline = joblib.load(Path(path))
        obj.is_fitted = True
        return obj
