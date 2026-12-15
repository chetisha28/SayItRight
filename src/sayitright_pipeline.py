"""Unified SayItRight Part 1 (ML) + Part 2 (NLP + RAG) Pipeline.

Connects Track B (`DomainClassifier`, `TokenRiskScorer`, `analyze_passage_ml`)
with Track A (`HybridGlossaryRAG`, `NLPNormalizer`) and emits a `SpeechPlan`
ready for Part 3 (Gradium TTS streaming + Closed-Loop Verification).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from src.ml_domain_classifier import DomainClassifier, load_domain_dataset
from src.ml_risk_scorer import MLAnalysisResult, TokenRiskScorer, analyze_passage_ml
from src.nlp_normalizer import NLPNormalizer, NormalizedResult, split_sentences
from src.rag_glossary import GlossaryEntry, HybridGlossaryRAG

_DEFAULT_TRAIN_PATH = Path(__file__).resolve().parent.parent / "data" / "ml_domain_train.jsonl"

DOMAIN_VOICE_PROFILES: dict[str, dict[str, object]] = {
    "finance_bank": {"style": "precise_financial", "speed": 0.95, "pause_ms": 350, "padding_bonus": 0.6},
    "medical_rx": {"style": "calm_clinical", "speed": 0.92, "pause_ms": 400, "padding_bonus": 0.8},
    "travel_booking": {"style": "clear_concierge", "speed": 0.96, "pause_ms": 350, "padding_bonus": 0.4},
    "names_places": {"style": "warm_articulate", "speed": 0.93, "pause_ms": 350, "padding_bonus": 0.8},
    "math_ml_paper": {"style": "crisp_academic", "speed": 0.94, "pause_ms": 350, "padding_bonus": 0.6},
    "code_cli_api": {"style": "crisp_technical", "speed": 0.96, "pause_ms": 300, "padding_bonus": 0.4},
    "general_mixed": {"style": "natural_conversational", "speed": 1.0, "pause_ms": 300, "padding_bonus": 0.0},
}


@dataclass(frozen=True)
class SpeechPlan:
    """Complete pre-TTS package produced by Part 1 + Part 2."""

    original_text: str
    ml_analysis: MLAnalysisResult
    normalized: NormalizedResult
    voice_profile: dict[str, object]
    spoken_script: str
    ssml_script: str
    tts_script: str
    pronunciation_hints: dict[str, str]
    critical_entities: list[str]


class SayItRightPipeline:
    """End-to-end text-to-spoken-plan engine combining ML, NLP, and Hybrid RAG."""

    def __init__(
        self,
        domain_classifier: DomainClassifier | None = None,
        risk_scorer: TokenRiskScorer | None = None,
        rag: HybridGlossaryRAG | None = None,
        normalizer: NLPNormalizer | None = None,
        train_path: str | Path | None = None,
        default_locale: str = "en-IN",
    ) -> None:
        self.domain_classifier = domain_classifier or DomainClassifier()
        if not self.domain_classifier.is_fitted:
            texts, labels = load_domain_dataset(train_path or _DEFAULT_TRAIN_PATH)
            self.domain_classifier.fit(texts, labels)

        self.risk_scorer = risk_scorer or TokenRiskScorer()
        if not self.risk_scorer.is_fitted:
            self.risk_scorer.fit()

        self.rag = rag or HybridGlossaryRAG()
        self.normalizer = normalizer or NLPNormalizer(rag=self.rag, default_locale=default_locale)

    def add_custom_pronunciation(
        self,
        term: str,
        spoken_form: str,
        phonetic_hint: str = "",
        domain: str = "names_places",
        aliases: Sequence[str] = (),
        persist: bool = True,
    ) -> GlossaryEntry:
        """Register a user-defined pronunciation override into the RAG memory."""
        return self.rag.add_custom_pronunciation(
            term=term,
            spoken_form=spoken_form,
            phonetic_hint=phonetic_hint,
            domain=domain,
            aliases=aliases,
            persist=persist,
        )

    def process(
        self,
        text: str,
        locale: str | None = None,
        domain_override: str | None = None,
    ) -> SpeechPlan:
        """Analyze text with Track B ML and transform it with Track A NLP + RAG."""
        ml_analysis = analyze_passage_ml(text, self.domain_classifier, self.risk_scorer)
        resolved_domain = domain_override or ml_analysis.domain_prediction.domain
        voice_profile = DOMAIN_VOICE_PROFILES.get(resolved_domain, DOMAIN_VOICE_PROFILES["general_mixed"])
        pause_ms = int(voice_profile.get("pause_ms", 350))

        # Line/sentence-level domain tagging for mixed-signal passages
        sentence_domains: list[str] | None = None
        if domain_override is None:
            segments = split_sentences(text)
            if len(segments) > 1:
                sentence_domains = []
                for seg in segments:
                    seg_pred = self.domain_classifier.predict(seg)
                    sentence_domains.append(
                        str(seg_pred.domain) if seg_pred.confidence >= 0.70 else str(resolved_domain)
                    )

        normalized = self.normalizer.normalize(
            text=text,
            ml_analysis=ml_analysis,
            domain=resolved_domain,
            locale=locale,
            pause_ms=pause_ms,
            sentence_domains=sentence_domains,
        )

        return SpeechPlan(
            original_text=text,
            ml_analysis=ml_analysis,
            normalized=normalized,
            voice_profile=voice_profile,
            spoken_script=normalized.spoken_script,
            ssml_script=normalized.ssml_script,
            tts_script=normalized.tts_script,
            pronunciation_hints=normalized.pronunciation_hints,
            critical_entities=normalized.critical_entities,
        )
