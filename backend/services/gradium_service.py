"""Gradium TTS/ASR synthesis, round-trip verification, and audio artifact service."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from backend.config import Settings
from backend.database import DatabaseManager
from backend.models import SessionHistoryRecord
from backend.schemas import (
    EvaluationMetricsSchema,
    RunSummarySchema,
    SynthesizeRequest,
    SynthesizeResponse,
)
from backend.services.pipeline_service import PipelineService
from src.gradium_pipeline import GradiumClientWrapper, synthesize_with_retry_detailed
from src.ml_evaluator import EvaluationResult, evaluate_tts_roundtrip, format_tensortonic_finding

_RUN_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")


class GradiumNotConfiguredError(RuntimeError):
    """Raised when live Gradium synthesis is requested without an API key."""


class InvalidAudioResponseError(RuntimeError):
    """Raised when Gradium returns empty or non-WAV audio bytes."""


def _eval_to_schema(ev: EvaluationResult) -> EvaluationMetricsSchema:
    return EvaluationMetricsSchema(
        wer=float(ev.wer),
        normalized_wer=float(ev.normalized_wer),
        cer=float(ev.cer),
        entity_preservation=float(ev.entity_preservation),
        failed_entities=list(ev.failed_entities),
        needs_retry=bool(ev.needs_retry),
    )


class GradiumService:
    """Coordinates live Gradium synthesis/ASR and persists A/B results in SQLite."""

    def __init__(
        self,
        settings: Settings,
        pipeline_service: PipelineService,
        db: DatabaseManager,
    ) -> None:
        self.settings = settings
        self.pipeline_service = pipeline_service
        self.db = db
        self.settings.audio_dir.mkdir(parents=True, exist_ok=True)

    def _build_client(self) -> GradiumClientWrapper:
        api_key = self.settings.resolve_gradium_api_key()
        if not api_key:
            raise GradiumNotConfiguredError(
                "GRADIUM_API_KEY is not configured on the server. Add it to .env to enable live speech synthesis."
            )
        return GradiumClientWrapper(api_key=api_key)

    @staticmethod
    def _validate_wav_bytes(audio_bytes: bytes, label: str) -> None:
        if not audio_bytes or not audio_bytes.startswith(b"RIFF"):
            raise InvalidAudioResponseError(
                f"Gradium {label} synthesis returned an invalid or empty WAV audio payload."
            )

    def synthesize_and_verify(self, req: SynthesizeRequest) -> SynthesizeResponse:
        client = self._build_client()
        plan, analysis = self.pipeline_service.analyze_raw(
            text=req.text,
            locale=req.locale,
            domain_override=req.domain_override,
        )

        run_id = uuid4().hex[:12]
        created_at = datetime.now(timezone.utc).isoformat()

        outcome = synthesize_with_retry_detailed(
            plan=plan,
            client=client,
            use_tts_script=req.use_tts_script,
            max_retries=1 if req.enable_retry else 0,
        )
        enh_tts = outcome.tts
        enh_stt = outcome.stt
        enh_eval = outcome.eval_result
        retried = outcome.retried
        selected_attempt = "retry" if outcome.selected_attempt == "retry" else "initial"
        initial_eval_schema = _eval_to_schema(outcome.initial_eval)
        retry_eval_schema = _eval_to_schema(outcome.retry_eval) if outcome.retry_eval else None

        self._validate_wav_bytes(enh_tts.audio_bytes, "enhanced")
        enh_filename = f"{run_id}_enhanced.wav"
        (self.settings.audio_dir / enh_filename).write_bytes(enh_tts.audio_bytes)
        enh_eval_schema = _eval_to_schema(enh_eval)

        raw_session_id: str | None = None
        raw_stt: str | None = None
        raw_eval_schema: EvaluationMetricsSchema | None = None
        raw_filename: str | None = None
        finding: dict[str, str] | None = None

        if req.include_raw_ab:
            raw_tts = client.synthesize(req.text)
            self._validate_wav_bytes(raw_tts.audio_bytes, "raw baseline")
            raw_stt = client.transcribe(raw_tts.audio_bytes)
            raw_eval = evaluate_tts_roundtrip(
                expected_spoken=plan.spoken_script,
                stt_transcript=raw_stt,
                expected_entities=plan.critical_entities,
            )
            raw_session_id = raw_tts.session_id
            raw_filename = f"{run_id}_raw.wav"
            (self.settings.audio_dir / raw_filename).write_bytes(raw_tts.audio_bytes)
            raw_eval_schema = _eval_to_schema(raw_eval)

            finding = format_tensortonic_finding(
                what_you_sent=req.text,
                session_id=raw_session_id,
                what_you_expected=plan.spoken_script,
                what_came_out=raw_stt,
                workaround=(
                    f"SayItRight ({analysis.resolved_domain}) -> "
                    f"Entity preservation {raw_eval.entity_preservation:.2f} to {enh_eval.entity_preservation:.2f}, "
                    f"NormWER {raw_eval.normalized_wer:.2f} to {enh_eval.normalized_wer:.2f} "
                    f"(Session: {enh_tts.session_id})"
                ),
            )

        self.db.save_run(
            {
                "id": run_id,
                "created_at": created_at,
                "mode": "ab_live" if req.include_raw_ab else "enhanced_live",
                "input_text": req.text,
                "locale": req.locale,
                "domain": analysis.resolved_domain,
                "confidence": analysis.confidence,
                "overall_risk": analysis.overall_risk_score,
                "spoken_script": analysis.spoken_script,
                "tts_script": analysis.tts_script,
                "ssml_script": analysis.ssml_script,
                "critical_entities": analysis.critical_entities,
                "raw_session_id": raw_session_id,
                "enhanced_session_id": enh_tts.session_id,
                "raw_stt": raw_stt,
                "enhanced_stt": enh_stt,
                "raw_eval": raw_eval_schema.model_dump() if raw_eval_schema else None,
                "enhanced_eval": enh_eval_schema.model_dump(),
                "retry_triggered": retried,
                "selected_attempt": selected_attempt,
                "initial_eval": initial_eval_schema.model_dump(),
                "retry_eval": retry_eval_schema.model_dump() if retry_eval_schema else None,
                "raw_audio_file": raw_filename,
                "enhanced_audio_file": enh_filename,
                "finding": finding,
            }
        )

        return SynthesizeResponse(
            run_id=run_id,
            created_at=created_at,
            analysis=analysis,
            enhanced_session_id=enh_tts.session_id,
            enhanced_stt=enh_stt,
            enhanced_eval=enh_eval_schema,
            enhanced_audio_url=f"/api/audio/{run_id}/enhanced",
            retry_triggered=retried,
            selected_attempt=selected_attempt,
            initial_eval=initial_eval_schema,
            retry_eval=retry_eval_schema,
            raw_session_id=raw_session_id,
            raw_stt=raw_stt,
            raw_eval=raw_eval_schema,
            raw_audio_url=f"/api/audio/{run_id}/raw" if raw_filename else None,
            finding=finding,
        )

    def get_audio_path(self, run_id: str, kind: str) -> Path | None:
        if kind not in {"raw", "enhanced"} or not _RUN_ID_RE.match(run_id):
            return None
        row = self.db.get_run(run_id)
        if not row:
            return None
        filename = row.raw_audio_file if kind == "raw" else row.enhanced_audio_file
        if not filename:
            return None
        candidate = (self.settings.audio_dir / filename).resolve()
        if candidate.parent != self.settings.audio_dir.resolve() or not candidate.exists():
            return None
        return candidate

    def list_runs(self, limit: int = 25, mode: str | None = None) -> list[RunSummarySchema]:
        rows = self.db.list_runs(limit=limit, mode=mode)
        return [self._record_to_summary(row) for row in rows]

    def get_run(self, run_id: str) -> RunSummarySchema | None:
        row = self.db.get_run(run_id)
        return self._record_to_summary(row) if row else None

    def delete_run(self, run_id: str) -> bool:
        deleted = self.db.delete_run(run_id)
        if deleted is None:
            return False
        for fname in (deleted.raw_audio_file, deleted.enhanced_audio_file):
            if fname:
                path = (self.settings.audio_dir / fname).resolve()
                if path.parent == self.settings.audio_dir.resolve() and path.exists():
                    path.unlink(missing_ok=True)
        return True

    @staticmethod
    def _record_to_summary(row: SessionHistoryRecord) -> RunSummarySchema:
        return RunSummarySchema(
            id=row.id,
            created_at=row.created_at,
            mode=row.mode,
            input_text=row.input_text,
            locale=row.locale,
            domain=row.domain,
            confidence=row.confidence,
            overall_risk=row.overall_risk,
            spoken_script=row.spoken_script,
            tts_script=row.tts_script,
            ssml_script=row.ssml_script,
            critical_entities=list(row.critical_entities),
            raw_session_id=row.raw_session_id,
            enhanced_session_id=row.enhanced_session_id,
            raw_stt=row.raw_stt,
            enhanced_stt=row.enhanced_stt,
            raw_eval=EvaluationMetricsSchema(**row.raw_eval) if row.raw_eval else None,  # type: ignore[arg-type]
            enhanced_eval=EvaluationMetricsSchema(**row.enhanced_eval) if row.enhanced_eval else None,  # type: ignore[arg-type]
            retry_triggered=row.retry_triggered,
            selected_attempt="retry" if row.selected_attempt == "retry" else "initial",
            initial_eval=EvaluationMetricsSchema(**row.initial_eval) if row.initial_eval else None,  # type: ignore[arg-type]
            retry_eval=EvaluationMetricsSchema(**row.retry_eval) if row.retry_eval else None,  # type: ignore[arg-type]
            raw_audio_url=f"/api/audio/{row.id}/raw" if row.raw_audio_file else None,
            enhanced_audio_url=f"/api/audio/{row.id}/enhanced" if row.enhanced_audio_file else None,
            finding=row.finding,
        )
