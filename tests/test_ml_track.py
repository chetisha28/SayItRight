"""Unit and integration tests for Track B (ML Domain Classifier, Risk Scorer, Evaluator)."""

from __future__ import annotations

import json
from pathlib import Path

from src.ml_domain_classifier import DomainClassifier, load_domain_dataset
from src.ml_evaluator import (
    compute_cer,
    compute_entity_preservation,
    compute_wer,
    evaluate_tts_roundtrip,
    format_tensortonic_finding,
    phonetic_similarity,
    soundex,
)
from src.ml_risk_scorer import TokenRiskScorer, analyze_passage_ml

ROOT = Path(__file__).resolve().parent.parent


def test_domain_classifier_cv_and_unseen_passages() -> None:
    texts, labels = load_domain_dataset(ROOT / "data" / "ml_domain_train.jsonl")
    assert len(texts) == 70

    clf = DomainClassifier()
    cv = clf.cross_validate(texts, labels, cv=5)
    assert cv["accuracy_mean"] >= 0.85
    assert cv["macro_f1_mean"] >= 0.85

    holdout = clf.evaluate_holdout(texts, labels, test_size=0.25)
    assert holdout["accuracy"] >= 0.80

    passages = [
        json.loads(line)["text"]
        for line in (ROOT / "data" / "passages.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(passages) == 30

    # Check representative unseen passages across distinct domains
    assert clf.predict(passages[0]).domain == "finance_bank"
    assert clf.predict(passages[1]).domain == "medical_rx"
    assert clf.predict(passages[3]).domain == "travel_booking"
    assert clf.predict(passages[6]).domain == "names_places"
    assert clf.predict(passages[10]).domain == "math_ml_paper"
    assert clf.predict(passages[14]).domain == "code_cli_api"
    assert clf.predict(passages[24]).domain == "general_mixed"


def test_token_risk_scorer_and_contract() -> None:
    texts, labels = load_domain_dataset(ROOT / "data" / "ml_domain_train.jsonl")
    clf = DomainClassifier().fit(texts, labels)
    scorer = TokenRiskScorer().fit()

    assert len(scorer.feature_importance()) == 11
    assert scorer.score_token("morning").risk_level == "low"
    assert scorer.score_token("INV-2026-00417").risk_level == "high"
    assert scorer.score_token("Okonkwo-Hernández").risk_level == "high"
    assert scorer.score_token("BID").risk_level == "high"
    assert scorer.score_token("kv_cache_append").risk_level == "high"

    sample = "Statement for account ending 4471. Nov 03: AMAZON.COM *MKTP 23.49 DR."
    analysis = analyze_passage_ml(sample, clf, scorer)
    assert analysis.domain_prediction.domain == "finance_bank"
    flagged = {t.token for t in analysis.high_risk_tokens}
    assert "4471." in flagged or "4471" in flagged
    assert "DR." in flagged or "DR" in flagged


def test_ml_evaluator_metrics_and_findings() -> None:
    assert compute_wer("one two three", "one two three") == 0.0
    assert compute_wer("one two three", "one four three") == 1 / 3
    assert compute_cer("abc", "abc") == 0.0

    assert soundex("Smith") == soundex("Smythe")
    assert phonetic_similarity("Azithromycin", "Azithromyzin") > 0.85

    score, failed = compute_entity_preservation(
        ["4471", "12,071.37", "36.99"],
        "statement for account ending 4471 closing balance 12071.37 apr 36.99",
    )
    assert score == 1.0
    assert failed == []

    # Spoken-word numbers returned by STT (e.g., 'twenty three point four nine') should also match '23.49'
    spoken_score, spoken_failed = compute_entity_preservation(
        ["4471", "23.49", "debit"],
        "statement for account ending four four seven one twenty three point four nine debit",
    )
    assert spoken_score == 1.0
    assert spoken_failed == []

    res = evaluate_tts_roundtrip(
        expected_spoken="account ending 4471 debit 23.49",
        stt_transcript="account ending 4471 doctor 23.49",
        expected_entities=["4471", "23.49"],
    )
    assert res.entity_preservation == 1.0
    assert res.wer > 0.0

    res_fail = evaluate_tts_roundtrip(
        expected_spoken="account ending 4471",
        stt_transcript="account ending 4479",
        expected_entities=["4471"],
    )
    assert res_fail.needs_retry is True
    assert res_fail.failed_entities == ["4471"]

    finding = format_tensortonic_finding(
        what_you_sent="23.49 DR.",
        session_id="sess_abc123",
        what_you_expected="twenty-three point four nine debit",
        what_came_out="twenty-three point four nine doctor",
        workaround="SayItRight expanded DR -> debit using finance_bank domain + RAG glossary",
    )
    assert finding["Gradium session ID"] == "sess_abc123"
