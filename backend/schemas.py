"""Pydantic v2 request and response schemas for the SayItRight API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from src.ml_domain_classifier import DOMAINS


def _validate_domain_value(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if cleaned not in DOMAINS:
        raise ValueError(f"Unsupported domain {cleaned!r}. Expected one of: {', '.join(DOMAINS)}")
    return cleaned


class HealthResponse(BaseModel):
    status: Literal["ok"]
    pipeline_ready: bool
    gradium_configured: bool
    glossary_entries_count: int
    custom_entries_count: int
    available_domains: list[str]


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000, description="Raw input passage to enhance")
    locale: Literal["en-IN", "en-US"] = Field(default="en-IN", description="Date interpretation locale")
    domain_override: str | None = Field(default=None, description="Optional manual domain override")
    save_history: bool = Field(default=True, description="Whether to persist this analysis run in SQLite history")

    @field_validator("text")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Input text must not be empty or whitespace.")
        return stripped

    @field_validator("domain_override")
    @classmethod
    def _check_domain(cls, value: str | None) -> str | None:
        return _validate_domain_value(value)


class DomainProbability(BaseModel):
    domain: str
    probability: float


class TokenRiskSchema(BaseModel):
    token: str
    risk_score: float
    risk_level: Literal["low", "medium", "high"]
    reasons: list[str]
    context_window: str


class TaggedSpanSchema(BaseModel):
    raw: str
    entity_type: str
    spoken: str


class AnalyzeResponse(BaseModel):
    history_id: str | None = None
    created_at: str | None = None
    original_text: str
    locale: str
    predicted_domain: str
    resolved_domain: str
    confidence: float
    top_domain_probabilities: list[DomainProbability]
    overall_risk_score: float
    token_risks: list[TokenRiskSchema]
    high_risk_tokens: list[TokenRiskSchema]
    medium_risk_tokens: list[TokenRiskSchema]
    sentences: list[str]
    normalized_sentences: list[str]
    spoken_script: str
    ssml_script: str
    tts_script: str
    pronunciation_hints: dict[str, str]
    critical_entities: list[str]
    tagged_spans: list[TaggedSpanSchema]
    voice_profile: dict[str, object]


class ExamplePassageItem(BaseModel):
    id: int | str
    text: str
    category: str = "passage"


class ConversationExampleItem(BaseModel):
    id: int
    role: str
    text: str
    interrupt_after_ms: int | None = None


class ExamplesResponse(BaseModel):
    passages: list[ExamplePassageItem]
    conversations: list[ConversationExampleItem]


class GlossaryEntrySchema(BaseModel):
    id: str
    term: str
    aliases: list[str]
    domain: str
    spoken_form: str
    phonetic_hint: str
    usage_context: str
    case_sensitive: bool
    source: str
    created_at: str | None = None
    updated_at: str | None = None


class GlossaryListResponse(BaseModel):
    total: int
    entries: list[GlossaryEntrySchema]


class CustomPronunciationRequest(BaseModel):
    term: str = Field(..., min_length=1, max_length=120)
    spoken_form: str = Field(..., min_length=1, max_length=200)
    phonetic_hint: str = Field(default="", max_length=200)
    domain: str = Field(default="names_places")
    usage_context: str = Field(default="user custom pronunciation override", max_length=300)
    aliases: list[str] = Field(default_factory=list)
    case_sensitive: bool = False

    @field_validator("term", "spoken_form")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must not be blank.")
        return stripped

    @field_validator("domain")
    @classmethod
    def _valid_domain(cls, value: str) -> str:
        checked = _validate_domain_value(value)
        assert checked is not None
        return checked


class CustomPronunciationResponse(BaseModel):
    entry: GlossaryEntrySchema
    total_glossary_entries: int


class EvaluationMetricsSchema(BaseModel):
    wer: float
    normalized_wer: float
    cer: float
    entity_preservation: float
    failed_entities: list[str]
    needs_retry: bool


class SynthesizeRequest(AnalyzeRequest):
    include_raw_ab: bool = True
    use_tts_script: bool = True
    enable_retry: bool = True


class SynthesizeResponse(BaseModel):
    run_id: str
    created_at: str
    analysis: AnalyzeResponse
    enhanced_session_id: str
    enhanced_stt: str
    enhanced_eval: EvaluationMetricsSchema
    enhanced_audio_url: str
    retry_triggered: bool
    selected_attempt: Literal["initial", "retry"] = "initial"
    initial_eval: EvaluationMetricsSchema | None = None
    retry_eval: EvaluationMetricsSchema | None = None
    raw_session_id: str | None = None
    raw_stt: str | None = None
    raw_eval: EvaluationMetricsSchema | None = None
    raw_audio_url: str | None = None
    finding: dict[str, str] | None = None


class RunSummarySchema(BaseModel):
    id: str
    created_at: str
    mode: str
    input_text: str
    locale: str
    domain: str
    confidence: float
    overall_risk: float
    spoken_script: str
    tts_script: str
    ssml_script: str | None = None
    critical_entities: list[str] = Field(default_factory=list)
    raw_session_id: str | None = None
    enhanced_session_id: str | None = None
    raw_stt: str | None = None
    enhanced_stt: str | None = None
    raw_eval: EvaluationMetricsSchema | None = None
    enhanced_eval: EvaluationMetricsSchema | None = None
    retry_triggered: bool = False
    selected_attempt: Literal["initial", "retry"] = "initial"
    initial_eval: EvaluationMetricsSchema | None = None
    retry_eval: EvaluationMetricsSchema | None = None
    raw_audio_url: str | None = None
    enhanced_audio_url: str | None = None
    finding: dict[str, str] | None = None


class RunsListResponse(BaseModel):
    total: int
    runs: list[RunSummarySchema]


class ExtractedSectionSchema(BaseModel):
    index: int
    label: str
    text: str
    extraction_method: str
    confidence: float | None = None
    warnings: list[str] = Field(default_factory=list)
    preview_url: str | None = None


class DocumentExtractResponse(BaseModel):
    document_id: str
    filename: str
    file_type: str
    status: Literal["ready", "warning", "empty"]
    extracted_text: str
    sections: list[ExtractedSectionSchema]
    warnings: list[str] = Field(default_factory=list)
    file_url: str | None = None
    max_pdf_pages: int = 25


class DocumentSectionInput(BaseModel):
    index: int
    label: str
    text: str


class DocumentProcessRequest(BaseModel):
    document_id: str | None = None
    sections: list[DocumentSectionInput] = Field(default_factory=list)
    selected_indices: list[int] | None = None
    override_text: str | None = None
    locale: Literal["en-IN", "en-US"] = "en-IN"
    domain_override: str | None = None
    save_history: bool = True

    @field_validator("domain_override")
    @classmethod
    def _check_doc_domain(cls, value: str | None) -> str | None:
        return _validate_domain_value(value)


class ProcessedSectionResult(BaseModel):
    index: int
    label: str
    original_text: str
    spoken_script: str
    tts_script: str
    resolved_domain: str
    pronunciation_hints: dict[str, str]
    critical_entities: list[str]
    tagged_spans: list[TaggedSpanSchema]


class DocumentProcessResponse(BaseModel):
    document_id: str | None = None
    history_id: str | None = None
    filename: str
    file_type: str
    analysis: AnalyzeResponse
    sections: list[ProcessedSectionResult]
