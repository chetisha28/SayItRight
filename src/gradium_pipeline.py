"""Live Gradium TTS + ASR (STT) Pipeline & A/B Benchmark Runner (Part 3).

Handles:
- Loading GRADIUM_API_KEY from environment / .env (never hardcoded)
- Calling Gradium REST TTS and capturing X-Gradium-Session-Id response headers
- Calling Gradium REST ASR (STT) for closed-loop round-trip verification
- Running Raw Gradium vs SayItRight A/B comparisons & exporting TensorTonic Findings
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import requests

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_args: object, **_kwargs: object) -> bool:
        return False

from src.ml_evaluator import EvaluationResult, evaluate_tts_roundtrip, format_tensortonic_finding
from src.sayitright_pipeline import SayItRightPipeline, SpeechPlan

DEFAULT_TTS_URL = "https://api.gradium.ai/api/speech/tts"
DEFAULT_ASR_URL = "https://api.gradium.ai/api/speech/asr"
DEFAULT_VOICE_ID = "Bla6SbVMczYnOhfK"


@dataclass(frozen=True)
class TTSResponse:
    """Audio payload and session metadata returned by Gradium TTS."""

    audio_bytes: bytes
    session_id: str
    residency: str
    status_code: int


@dataclass(frozen=True)
class RetrySynthesisOutcome:
    """Detailed result of enhanced TTS synthesis + closed-loop verification + retry."""

    tts: TTSResponse
    stt: str
    eval_result: EvaluationResult
    retried: bool
    selected_attempt: str
    initial_session_id: str
    initial_eval: EvaluationResult
    retry_session_id: str | None = None
    retry_eval: EvaluationResult | None = None


@dataclass(frozen=True)
class ABComparisonRow:
    """Side-by-side Baseline (Raw) vs SayItRight comparison for one passage."""

    passage_id: int | str
    domain: str
    raw_text: str
    spoken_script: str
    raw_session_id: str
    enhanced_session_id: str
    raw_stt: str
    enhanced_stt: str
    raw_eval: EvaluationResult
    enhanced_eval: EvaluationResult
    raw_audio_path: str
    enhanced_audio_path: str
    retry_triggered: bool = False


class GradiumClientWrapper:
    """Lightweight REST client for Gradium TTS and ASR with session ID tracking."""

    def __init__(
        self,
        api_key: str | None = None,
        voice_id: str = DEFAULT_VOICE_ID,
        tts_url: str = DEFAULT_TTS_URL,
        asr_url: str = DEFAULT_ASR_URL,
        timeout: int = 120,
        env_path: str | Path | None = None,
    ) -> None:
        if env_path is not None:
            load_dotenv(env_path)
        else:
            load_dotenv()

        self.api_key = api_key or os.getenv("GRADIUM_API_KEY", "")
        if not self.api_key:
            raise ValueError("GRADIUM_API_KEY is not set. Add it to .env or environment variables.")

        self.voice_id = voice_id
        self.tts_url = tts_url
        self.asr_url = asr_url
        self.timeout = timeout

    def synthesize(
        self,
        text: str,
        voice_id: str | None = None,
        output_format: str = "wav",
        padding_bonus: float | None = None,
    ) -> TTSResponse:
        """Call Gradium TTS and return audio bytes plus X-Gradium-Session-Id."""
        body: dict[str, object] = {
            "text": text,
            "voice_id": voice_id or self.voice_id,
            "output_format": output_format,
            "only_audio": True,
        }
        if padding_bonus is not None:
            body["json_config"] = {"padding_bonus": float(padding_bonus)}

        resp = requests.post(
            self.tts_url,
            headers={
                "x-api-key": self.api_key,
                "Content-Type": "application/json",
            },
            json=body,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        if not resp.content:
            raise ValueError("Gradium TTS returned an empty audio payload.")
        if output_format == "wav" and not resp.content.startswith(b"RIFF"):
            raise ValueError("Gradium TTS returned invalid WAV audio (missing RIFF header).")
        return TTSResponse(
            audio_bytes=resp.content,
            session_id=resp.headers.get("X-Gradium-Session-Id", ""),
            residency=resp.headers.get("x-gradium-residency", ""),
            status_code=resp.status_code,
        )

    def transcribe(self, wav_bytes: bytes, language: str = "en") -> str:
        """Transcribe WAV audio using Gradium ASR (NDJSON stream or JSON response)."""
        resp = requests.post(
            self.asr_url,
            params={"json_config": json.dumps({"language": language})},
            headers={
                "x-api-key": self.api_key,
                "Content-Type": "audio/wav",
            },
            data=wav_bytes,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        body = resp.text.strip()
        if not body:
            return ""

        lines = [line.strip() for line in body.splitlines() if line.strip()]
        try:
            if len(lines) > 1 or "ndjson" in resp.headers.get("Content-Type", "").lower():
                tokens: list[str] = []
                for line in lines:
                    event = json.loads(line)
                    if event.get("type") == "text" and isinstance(event.get("text"), str):
                        tokens.append(event["text"].strip())
                return " ".join(tok for tok in tokens if tok)

            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            raise ValueError("Gradium ASR returned malformed JSON response.") from exc
        if isinstance(payload, dict):
            if isinstance(payload.get("text"), str):
                return payload["text"].strip()
            if isinstance(payload.get("transcript"), str):
                return payload["transcript"].strip()
            if isinstance(payload.get("segments"), list):
                return " ".join(
                    str(seg.get("text", "")).strip() for seg in payload["segments"] if seg.get("text")
                ).strip()
        return str(payload).strip()


def synthesize_with_retry_detailed(
    plan: SpeechPlan,
    client: GradiumClientWrapper,
    use_tts_script: bool = True,
    max_retries: int = 1,
) -> RetrySynthesisOutcome:
    """Synthesize enhanced audio and run closed-loop ASR verification with detailed retry tracking."""
    tts_input = plan.tts_script if use_tts_script else plan.spoken_script
    raw_bonus = plan.voice_profile.get("padding_bonus")
    initial_bonus = float(raw_bonus) if isinstance(raw_bonus, (int, float)) else None
    initial_tts = client.synthesize(tts_input, padding_bonus=initial_bonus)
    initial_stt = client.transcribe(initial_tts.audio_bytes)
    initial_eval = evaluate_tts_roundtrip(
        expected_spoken=plan.spoken_script,
        stt_transcript=initial_stt,
        expected_entities=plan.critical_entities,
    )

    best_tts, best_stt, best_eval = initial_tts, initial_stt, initial_eval
    retried = False
    selected_attempt = "initial"
    retry_session_id: str | None = None
    retry_eval: EvaluationResult | None = None

    if initial_eval.needs_retry and max_retries > 0 and initial_eval.failed_entities:
        retried = True
        retry_text = tts_input
        for ent in initial_eval.failed_entities:
            retry_text = retry_text.replace(ent, f", {ent}, ")
        retry_tts = client.synthesize(retry_text, padding_bonus=0.4)
        retry_stt = client.transcribe(retry_tts.audio_bytes)
        retry_eval = evaluate_tts_roundtrip(
            expected_spoken=plan.spoken_script,
            stt_transcript=retry_stt,
            expected_entities=plan.critical_entities,
        )
        retry_session_id = retry_tts.session_id
        if (retry_eval.entity_preservation, -retry_eval.normalized_wer) > (
            initial_eval.entity_preservation,
            -initial_eval.normalized_wer,
        ):
            best_tts, best_stt, best_eval = retry_tts, retry_stt, retry_eval
            selected_attempt = "retry"

    return RetrySynthesisOutcome(
        tts=best_tts,
        stt=best_stt,
        eval_result=best_eval,
        retried=retried,
        selected_attempt=selected_attempt,
        initial_session_id=initial_tts.session_id,
        initial_eval=initial_eval,
        retry_session_id=retry_session_id,
        retry_eval=retry_eval,
    )


def synthesize_with_retry(
    plan: SpeechPlan,
    client: GradiumClientWrapper,
    use_tts_script: bool = True,
    max_retries: int = 1,
) -> tuple[TTSResponse, str, EvaluationResult, bool]:
    """Synthesize enhanced audio and run closed-loop ASR verification with self-correction retry."""
    outcome = synthesize_with_retry_detailed(
        plan=plan,
        client=client,
        use_tts_script=use_tts_script,
        max_retries=max_retries,
    )
    return outcome.tts, outcome.stt, outcome.eval_result, outcome.retried


def run_ab_benchmark(
    passages: Iterable[dict[str, object]],
    pipeline: SayItRightPipeline,
    client: GradiumClientWrapper,
    audio_dir: str | Path = "artifacts/audio_samples",
    use_tts_script: bool = True,
    enable_retry: bool = True,
) -> list[ABComparisonRow]:
    """Run Raw Gradium vs SayItRight TTS+STT A/B evaluation across passages."""
    out_dir = Path(audio_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[ABComparisonRow] = []

    for idx, item in enumerate(passages, start=1):
        raw_id = item.get("id", idx)
        pid: int | str = raw_id if isinstance(raw_id, (int, str)) else idx
        pid_slug = f"{pid:02d}" if isinstance(pid, int) else re.sub(r"[^A-Za-z0-9_-]+", "_", str(pid))
        raw_text = str(item["text"])
        plan: SpeechPlan = pipeline.process(raw_text)

        raw_tts = client.synthesize(raw_text)
        raw_stt = client.transcribe(raw_tts.audio_bytes)
        raw_eval = evaluate_tts_roundtrip(
            expected_spoken=plan.spoken_script,
            stt_transcript=raw_stt,
            expected_entities=plan.critical_entities,
        )

        enh_tts, enh_stt, enh_eval, retried = synthesize_with_retry(
            plan=plan,
            client=client,
            use_tts_script=use_tts_script,
            max_retries=1 if enable_retry else 0,
        )

        raw_wav = out_dir / f"passage_{pid_slug}_raw.wav"
        enh_wav = out_dir / f"passage_{pid_slug}_sayitright.wav"
        raw_wav.write_bytes(raw_tts.audio_bytes)
        enh_wav.write_bytes(enh_tts.audio_bytes)

        rows.append(
            ABComparisonRow(
                passage_id=pid,
                domain=plan.ml_analysis.domain_prediction.domain,
                raw_text=raw_text,
                spoken_script=plan.spoken_script,
                raw_session_id=raw_tts.session_id,
                enhanced_session_id=enh_tts.session_id,
                raw_stt=raw_stt,
                enhanced_stt=enh_stt,
                raw_eval=raw_eval,
                enhanced_eval=enh_eval,
                raw_audio_path=str(raw_wav),
                enhanced_audio_path=str(enh_wav),
                retry_triggered=retried,
            )
        )
    return rows


def extract_top_findings(rows: Iterable[ABComparisonRow], limit: int = 5) -> list[dict[str, str]]:
    """Select top baseline failures where SayItRight improved quality for TensorTonic Findings."""
    ranked = sorted(
        rows,
        key=lambda r: (
            (r.enhanced_eval.entity_preservation - r.raw_eval.entity_preservation),
            (r.raw_eval.wer - r.enhanced_eval.wer),
        ),
        reverse=True,
    )
    findings: list[dict[str, str]] = []
    for row in ranked[:limit]:
        findings.append(
            format_tensortonic_finding(
                what_you_sent=row.raw_text,
                session_id=row.raw_session_id,
                what_you_expected=row.spoken_script,
                what_came_out=row.raw_stt,
                workaround=(
                    f"SayItRight ({row.domain}) normalized text -> "
                    f"Entity preservation {row.raw_eval.entity_preservation:.2f} to "
                    f"{row.enhanced_eval.entity_preservation:.2f}, WER {row.raw_eval.wer:.2f} to "
                    f"{row.enhanced_eval.wer:.2f} (Session: {row.enhanced_session_id})"
                ),
            )
        )
    return findings
