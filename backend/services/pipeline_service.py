"""Singleton ML + NLP + RAG pipeline service backed by SQLite custom glossary & history."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from threading import Lock
from uuid import uuid4

from backend.config import Settings
from backend.database import DatabaseManager, DuplicateTermError
from backend.models import CustomPronunciationRecord
from backend.schemas import (
    AnalyzeResponse,
    ConversationExampleItem,
    CustomPronunciationRequest,
    DomainProbability,
    ExamplePassageItem,
    ExamplesResponse,
    GlossaryEntrySchema,
    TaggedSpanSchema,
    TokenRiskSchema,
)
from src.ml_domain_classifier import DOMAINS
from src.rag_glossary import GlossaryEntry, HybridGlossaryRAG
from src.sayitright_pipeline import SayItRightPipeline, SpeechPlan


class BuiltInEntryProtectedError(PermissionError):
    """Raised when a user tries to modify or delete a built-in glossary entry."""


class DuplicateCustomPronunciationError(ValueError):
    """Raised when attempting to create or rename to an existing custom term."""


def _make_custom_entry_id(term: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", term.strip().lower()).strip("_")
    suffix = uuid4().hex[:6]
    if slug:
        return f"custom_{slug}_{suffix}"
    digest = hashlib.sha1(term.strip().lower().encode("utf-8")).hexdigest()[:8]
    return f"custom_{digest}_{suffix}"


class PipelineService:
    """Holds a single pre-fitted SayItRightPipeline instance across requests."""

    def __init__(self, settings: Settings, db: DatabaseManager) -> None:
        self.settings = settings
        self.db = db
        self._lock = Lock()

        # SQLite is the single persistent store for custom pronunciations
        rag = HybridGlossaryRAG(
            glossary_path=settings.data_dir / "glossaries.json",
            custom_path=None,
        )
        self._custom_records: dict[str, CustomPronunciationRecord] = {}
        self._load_custom_records_into_rag(rag)

        self.pipeline = SayItRightPipeline(
            rag=rag,
            train_path=settings.data_dir / "ml_domain_train.jsonl",
            default_locale=settings.default_locale,
        )

    def _load_custom_records_into_rag(self, rag: HybridGlossaryRAG) -> None:
        records = self.db.list_custom_pronunciations()
        for rec in records:
            self._custom_records[rec.id] = rec
            rag.entries.append(
                GlossaryEntry(
                    id=rec.id,
                    term=rec.term,
                    aliases=tuple(rec.aliases),
                    domain=rec.domain,
                    spoken_form=rec.spoken_form,
                    phonetic_hint=rec.phonetic_hint,
                    usage_context=rec.usage_context,
                    case_sensitive=rec.case_sensitive,
                    source="user_custom",
                )
            )
        if records:
            rag._rebuild_indexes()

    def analyze_raw(
        self,
        text: str,
        locale: str = "en-IN",
        domain_override: str | None = None,
    ) -> tuple[SpeechPlan, AnalyzeResponse]:
        with self._lock:
            plan = self.pipeline.process(
                text=text,
                locale=locale,
                domain_override=domain_override,
            )
        return plan, self.plan_to_schema(plan, locale=locale)

    def analyze(
        self,
        text: str,
        locale: str = "en-IN",
        domain_override: str | None = None,
        save_history: bool = True,
    ) -> AnalyzeResponse:
        _, response = self.analyze_raw(
            text=text,
            locale=locale,
            domain_override=domain_override,
        )
        if save_history:
            history_id = uuid4().hex[:12]
            created_at = datetime.now(timezone.utc).isoformat()
            self.db.save_run(
                {
                    "id": history_id,
                    "created_at": created_at,
                    "mode": "analyze",
                    "input_text": response.original_text,
                    "locale": response.locale,
                    "domain": response.resolved_domain,
                    "confidence": response.confidence,
                    "overall_risk": response.overall_risk_score,
                    "spoken_script": response.spoken_script,
                    "tts_script": response.tts_script,
                    "ssml_script": response.ssml_script,
                    "critical_entities": response.critical_entities,
                }
            )
            response = response.model_copy(
                update={"history_id": history_id, "created_at": created_at}
            )
        return response

    @staticmethod
    def plan_to_schema(plan: SpeechPlan, locale: str) -> AnalyzeResponse:
        ml = plan.ml_analysis
        norm = plan.normalized
        pred = ml.domain_prediction

        def _to_risk_item(item) -> TokenRiskSchema:
            return TokenRiskSchema(
                token=str(item.token),
                risk_score=float(item.risk_score),
                risk_level=str(item.risk_level),  # type: ignore[arg-type]
                reasons=[str(r) for r in item.reasons],
                context_window=str(item.context_window),
            )

        return AnalyzeResponse(
            original_text=plan.original_text,
            locale=locale,
            predicted_domain=str(pred.domain),
            resolved_domain=str(norm.domain),
            confidence=float(pred.confidence),
            top_domain_probabilities=[
                DomainProbability(domain=str(dom), probability=float(prob))
                for dom, prob in pred.top_k
            ],
            overall_risk_score=float(ml.overall_risk_score),
            token_risks=[_to_risk_item(t) for t in ml.token_risks],
            high_risk_tokens=[_to_risk_item(t) for t in ml.high_risk_tokens],
            medium_risk_tokens=[_to_risk_item(t) for t in ml.medium_risk_tokens],
            sentences=list(norm.sentences),
            normalized_sentences=list(norm.normalized_sentences),
            spoken_script=norm.spoken_script,
            ssml_script=norm.ssml_script,
            tts_script=norm.tts_script,
            pronunciation_hints=dict(plan.pronunciation_hints),
            critical_entities=list(plan.critical_entities),
            tagged_spans=[
                TaggedSpanSchema(raw=s.raw, entity_type=s.entity_type, spoken=s.spoken)
                for s in norm.tagged_spans
            ],
            voice_profile={k: v for k, v in plan.voice_profile.items()},
        )

    def load_examples(self) -> ExamplesResponse:
        passages_path = self.settings.data_dir / "passages.jsonl"
        conversations_path = self.settings.data_dir / "conversations.jsonl"

        passages: list[ExamplePassageItem] = []
        if passages_path.exists():
            for idx, line in enumerate(passages_path.read_text(encoding="utf-8").splitlines(), start=1):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                passages.append(
                    ExamplePassageItem(
                        id=obj.get("id", idx),
                        text=obj["text"],
                        category=str(obj.get("category", "passage")),
                    )
                )

        conversations: list[ConversationExampleItem] = []
        if conversations_path.exists():
            for idx, line in enumerate(conversations_path.read_text(encoding="utf-8").splitlines(), start=1):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                conversations.append(
                    ConversationExampleItem(
                        id=idx,
                        role=str(obj.get("role", "user")),
                        text=obj["text"],
                        interrupt_after_ms=obj.get("interrupt_after_ms"),
                    )
                )

        return ExamplesResponse(passages=passages, conversations=conversations)

    def list_glossary(
        self,
        domain: str | None = None,
        source: str | None = None,
        query: str | None = None,
    ) -> list[GlossaryEntrySchema]:
        with self._lock:
            entries = list(self.pipeline.rag.entries)
            custom_meta = dict(self._custom_records)

        q = (query or "").strip().lower()
        filtered: list[GlossaryEntrySchema] = []
        for entry in entries:
            if domain and entry.domain != domain:
                continue
            if source and entry.source != source:
                continue
            if q:
                haystack = " ".join(
                    [entry.term, *entry.aliases, entry.spoken_form, entry.phonetic_hint, entry.usage_context]
                ).lower()
                if q not in haystack:
                    continue
            rec = custom_meta.get(entry.id)
            filtered.append(self._entry_to_schema(entry, rec=rec))
        return filtered

    def add_custom_pronunciation(
        self, req: CustomPronunciationRequest
    ) -> tuple[GlossaryEntrySchema, int]:
        entry_id = _make_custom_entry_id(req.term)
        try:
            rec = self.db.create_custom_pronunciation(
                entry_id=entry_id,
                term=req.term,
                spoken_form=req.spoken_form,
                phonetic_hint=req.phonetic_hint,
                domain=req.domain,
                usage_context=req.usage_context,
                aliases=list(req.aliases),
                case_sensitive=req.case_sensitive,
            )
        except DuplicateTermError as exc:
            raise DuplicateCustomPronunciationError(str(exc)) from exc

        new_entry = GlossaryEntry(
            id=rec.id,
            term=rec.term,
            aliases=tuple(rec.aliases),
            domain=rec.domain,
            spoken_form=rec.spoken_form,
            phonetic_hint=rec.phonetic_hint,
            usage_context=rec.usage_context,
            case_sensitive=rec.case_sensitive,
            source="user_custom",
        )
        with self._lock:
            self._custom_records[rec.id] = rec
            self.pipeline.rag.entries.append(new_entry)
            self.pipeline.rag._rebuild_indexes()
            total = len(self.pipeline.rag.entries)

        return self._entry_to_schema(new_entry, rec=rec), total

    def _assert_not_builtin(self, entry_id: str) -> None:
        with self._lock:
            is_builtin = any(
                e.id == entry_id and e.source == "built_in"
                for e in self.pipeline.rag.entries
            )
        if is_builtin:
            raise BuiltInEntryProtectedError(
                f"Built-in glossary entry {entry_id!r} cannot be modified or deleted."
            )

    def update_custom_pronunciation(
        self,
        entry_id: str,
        req: CustomPronunciationRequest,
    ) -> tuple[GlossaryEntrySchema, int] | None:
        self._assert_not_builtin(entry_id)
        try:
            rec = self.db.update_custom_pronunciation(
                entry_id=entry_id,
                new_id=entry_id,
                term=req.term,
                spoken_form=req.spoken_form,
                phonetic_hint=req.phonetic_hint,
                domain=req.domain,
                usage_context=req.usage_context,
                aliases=list(req.aliases),
                case_sensitive=req.case_sensitive,
            )
        except DuplicateTermError as exc:
            raise DuplicateCustomPronunciationError(str(exc)) from exc

        if rec is None:
            return None

        updated_entry = GlossaryEntry(
            id=rec.id,
            term=rec.term,
            aliases=tuple(rec.aliases),
            domain=rec.domain,
            spoken_form=rec.spoken_form,
            phonetic_hint=rec.phonetic_hint,
            usage_context=rec.usage_context,
            case_sensitive=rec.case_sensitive,
            source="user_custom",
        )
        with self._lock:
            self._custom_records.pop(entry_id, None)
            self._custom_records[rec.id] = rec
            self.pipeline.rag.entries = [
                e
                for e in self.pipeline.rag.entries
                if not (e.source == "user_custom" and e.id == entry_id)
            ]
            self.pipeline.rag.entries.append(updated_entry)
            self.pipeline.rag._rebuild_indexes()
            total = len(self.pipeline.rag.entries)

        return self._entry_to_schema(updated_entry, rec=rec), total

    def delete_custom_pronunciation(self, entry_id: str) -> bool:
        self._assert_not_builtin(entry_id)
        removed_db = self.db.delete_custom_pronunciation(entry_id)
        with self._lock:
            self._custom_records.pop(entry_id, None)
            before = len(self.pipeline.rag.entries)
            self.pipeline.rag.entries = [
                e
                for e in self.pipeline.rag.entries
                if not (e.source == "user_custom" and e.id == entry_id)
            ]
            removed_rag = len(self.pipeline.rag.entries) < before
            if removed_rag:
                self.pipeline.rag._rebuild_indexes()
        return removed_db or removed_rag

    def stats(self) -> dict[str, object]:
        with self._lock:
            entries = self.pipeline.rag.entries
            total = len(entries)
            custom = sum(1 for e in entries if e.source == "user_custom")
        return {
            "glossary_entries_count": total,
            "custom_entries_count": custom,
            "available_domains": list(DOMAINS),
        }

    @staticmethod
    def _entry_to_schema(
        entry: GlossaryEntry,
        rec: CustomPronunciationRecord | None = None,
    ) -> GlossaryEntrySchema:
        return GlossaryEntrySchema(
            id=entry.id,
            term=entry.term,
            aliases=list(entry.aliases),
            domain=entry.domain,
            spoken_form=entry.spoken_form,
            phonetic_hint=entry.phonetic_hint,
            usage_context=entry.usage_context,
            case_sensitive=entry.case_sensitive,
            source=entry.source,
            created_at=rec.created_at if rec else None,
            updated_at=rec.updated_at if rec else None,
        )
