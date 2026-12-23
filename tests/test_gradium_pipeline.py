"""Unit tests for Gradium pipeline (mocked HTTP) and enhanced NLP/Evaluator rules."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.gradium_pipeline import (
    GradiumClientWrapper,
    extract_top_findings,
    run_ab_benchmark,
    synthesize_with_retry,
    synthesize_with_retry_detailed,
)
from src.ml_evaluator import canonicalize_for_wer, evaluate_tts_roundtrip
from src.sayitright_pipeline import SayItRightPipeline


def test_gradium_ndjson_asr_and_retry_loop(tmp_path: Path) -> None:
    client = GradiumClientWrapper(api_key="test_key_only")

    tts_resp = MagicMock()
    tts_resp.status_code = 200
    tts_resp.content = b"RIFFfakewav"
    tts_resp.headers = {"X-Gradium-Session-Id": "sess_tts_1", "x-gradium-residency": "none"}
    tts_resp.raise_for_status = MagicMock()

    ndjson_body = "\n".join(
        [
            json.dumps({"type": "ready", "request_id": "req1"}),
            json.dumps({"type": "step", "step_idx": 0}),
            json.dumps({"type": "text", "text": "Statement for account ending 4471."}),
            json.dumps({"type": "end_of_stream"}),
        ]
    )
    asr_resp = MagicMock()
    asr_resp.status_code = 200
    asr_resp.text = ndjson_body
    asr_resp.headers = {"Content-Type": "application/x-ndjson"}
    asr_resp.raise_for_status = MagicMock()

    with patch("src.gradium_pipeline.requests.post", side_effect=[tts_resp, asr_resp]) as mock_post:
        synth = client.synthesize("Hello", padding_bonus=0.6)
        assert synth.session_id == "sess_tts_1"
        assert mock_post.call_args_list[0].kwargs["json"]["json_config"] == {"padding_bonus": 0.6}
        transcript = client.transcribe(synth.audio_bytes)
        assert transcript == "Statement for account ending 4471."

    # Verify self-correction triggers when critical entity fails on first attempt
    pipe = SayItRightPipeline(default_locale="en-IN")
    plan = pipe.process("Account ending 4471")
    with (
        patch.object(
            client,
            "synthesize",
            side_effect=[
                MagicMock(audio_bytes=b"a1", session_id="s1", residency="none", status_code=200),
                MagicMock(audio_bytes=b"a2", session_id="s2", residency="none", status_code=200),
            ],
        ),
        patch.object(
            client,
            "transcribe",
            side_effect=["Account ending 4479", "Account ending 4471"],
        ),
    ):
        best_tts, best_stt, best_eval, retried = synthesize_with_retry(plan, client)
        assert retried is True
        assert best_tts.session_id == "s2"
        assert best_eval.entity_preservation == 1.0

    # Verify run_ab_benchmark + extract_top_findings end-to-end with mocked client
    with (
        patch.object(
            client,
            "synthesize",
            side_effect=[
                MagicMock(audio_bytes=b"raw_wav", session_id="raw_s1", residency="none", status_code=200),
                MagicMock(audio_bytes=b"fix_wav", session_id="fix_s1", residency="none", status_code=200),
            ],
        ),
        patch.object(
            client,
            "transcribe",
            side_effect=[
                "Account ending 4,479.",
                "Account ending 4471.",
            ],
        ),
    ):
        rows = run_ab_benchmark([{"id": "inv-001", "text": "Account ending 4471."}], pipe, client, audio_dir=tmp_path)
        assert len(rows) == 1
        assert rows[0].passage_id == "inv-001"
        assert rows[0].raw_audio_path.endswith("passage_inv-001_raw.wav")
        findings = extract_top_findings(rows)
        assert findings[0]["Gradium session ID"] == "raw_s1"


def test_enhanced_nlp_medical_math_invoice_and_tts_script() -> None:
    pipe = SayItRightPipeline(default_locale="en-IN")

    # Passage #01 bank merchant + payroll month
    p1 = pipe.process("Nov 04: ZELLE/P2P/DOORDASH 41.85 DR. Nov 05: ACH CR PAYROLL OCT 4,850.00 CR.")
    assert "Zelle, peer to peer, Doordash" in p1.spoken_script
    assert "payroll October" in p1.spoken_script

    # Passage #02 medical dosage ratio, 'for 7 days', DEA number + O disambiguation
    p2 = pipe.process("Rx: Amoxicillin-clavulanate 875 mg/125 mg PO BID × 7 days. DEA # FO1234563.")
    assert "eight hundred seventy-five milligrams over one hundred twenty-five milligrams" in p2.spoken_script
    assert "for seven days" in p2.spoken_script
    assert "D E A number F letter O, one two three four five six three" in p2.spoken_script

    # Passage #07 phonetic hints applied in tts_script while keeping spoken_script clean
    p7 = pipe.process("The panel: Siobhan Ní Mhaoldhomhnaigh, Nguyễn Thị Hồng Nhung, Łódź.")
    assert "Nguyễn" in p7.spoken_script
    assert "nwin" in p7.tts_script
    assert "shih-vawn" in p7.tts_script
    assert "woodge" in p7.tts_script

    # Passage #11 & #30 math transpose + invoice units + US ZIP
    p11 = pipe.process("Attention is computed as softmax(QKᵀ/√d_k)V at seq len 8192, vs. 41%.")
    assert "Q K transpose" in p11.spoken_script
    assert "sequence length" in p11.spoken_script
    assert "versus" in p11.spoken_script

    p30 = pipe.process("San Francisco, CA 94103. H100 80GB @ $12.49/hr.")
    assert "California, nine four one zero three" in p30.spoken_script
    assert "H one hundred, eighty gigabytes" in p30.spoken_script
    assert "per hour" in p30.spoken_script
    assert "<break" not in p30.tts_script

    # Canonical WER bridges spoken numbers and ASR digits
    assert canonicalize_for_wer("forty dollars and seventy cents") == canonicalize_for_wer("$40.70")
    res = evaluate_tts_roundtrip("forty dollars and seventy cents", "$40.70", expected_entities=["40.70"])
    assert res.normalized_wer == 0.0
    assert res.entity_preservation == 1.0


def test_gradium_validation_and_retry_selection() -> None:
    client = GradiumClientWrapper(api_key="test_key_only")

    bad_wav = MagicMock(status_code=200, content=b"<html>not wav</html>", raise_for_status=MagicMock())
    with patch("src.gradium_pipeline.requests.post", return_value=bad_wav):
        with pytest.raises(ValueError, match="invalid WAV"):
            client.synthesize("Hello", output_format="wav")

    bad_json = MagicMock(status_code=200, text="not-json", headers={"Content-Type": "application/json"}, raise_for_status=MagicMock())
    with patch("src.gradium_pipeline.requests.post", return_value=bad_json):
        with pytest.raises(ValueError, match="malformed JSON"):
            client.transcribe(b"RIFFwav")

    pipe = SayItRightPipeline(default_locale="en-IN")
    plan = pipe.process("Account ending 4471")
    with (
        patch.object(
            client,
            "synthesize",
            side_effect=[
                MagicMock(audio_bytes=b"RIFF1", session_id="s_init", residency="us", status_code=200),
                MagicMock(audio_bytes=b"RIFF2", session_id="s_retry", residency="us", status_code=200),
            ],
        ) as mock_synth,
        patch.object(
            client,
            "transcribe",
            side_effect=["Account ending 4479", "Account ending 4479 bad extra words"],
        ),
    ):
        outcome = synthesize_with_retry_detailed(plan, client)
        assert outcome.retried is True
        assert outcome.selected_attempt == "initial"
        assert outcome.tts.session_id == "s_init"
        assert outcome.retry_session_id == "s_retry"
        assert mock_synth.call_args_list[0].kwargs["padding_bonus"] == plan.voice_profile.get("padding_bonus")
