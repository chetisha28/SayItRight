"""Typed persistence models for SQLite storage."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CustomPronunciationRecord:
    """Database record for a user-created custom pronunciation entry."""

    id: str
    term: str
    term_key: str
    spoken_form: str
    phonetic_hint: str
    domain: str
    usage_context: str
    aliases: list[str] = field(default_factory=list)
    case_sensitive: bool = False
    created_at: str = ""
    updated_at: str = ""


@dataclass(frozen=True)
class SessionHistoryRecord:
    """Database record for an analyze or live synthesis session."""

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
    ssml_script: str
    critical_entities: list[str] = field(default_factory=list)
    raw_session_id: str | None = None
    enhanced_session_id: str | None = None
    raw_stt: str | None = None
    enhanced_stt: str | None = None
    raw_eval: dict[str, object] | None = None
    enhanced_eval: dict[str, object] | None = None
    retry_triggered: bool = False
    selected_attempt: str = "initial"
    initial_eval: dict[str, object] | None = None
    retry_eval: dict[str, object] | None = None
    raw_audio_file: str | None = None
    enhanced_audio_file: str | None = None
    finding: dict[str, str] | None = None
