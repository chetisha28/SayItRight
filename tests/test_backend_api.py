"""FastAPI backend tests using isolated temp storage and mocked Gradium API."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import requests

from backend.config import REPO_ROOT, Settings
from backend.main import create_app
from src.gradium_pipeline import TTSResponse


def _make_test_settings(tmp_path: Path, env_file: Path | None = None) -> Settings:
    return Settings(
        repo_root=REPO_ROOT,
        env_path=env_file if env_file is not None else (tmp_path / "missing.env"),
        data_dir=REPO_ROOT / "data",
        artifacts_dir=tmp_path / "artifacts",
        db_path=tmp_path / "artifacts" / "sayitright.db",
        custom_glossary_path=tmp_path / "artifacts" / "custom_pronunciations.json",
        audio_dir=tmp_path / "artifacts" / "audio_runs",
    )


def test_health_examples_and_cors(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("GRADIUM_API_KEY", raising=False)
    monkeypatch.delenv("GRADIUM_API", raising=False)
    app = create_app(_make_test_settings(tmp_path))

    with TestClient(app) as client:
        res = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
        assert res.status_code == 200
        assert res.headers.get("access-control-allow-origin") == "http://localhost:5173"
        body = res.json()
        assert body["status"] == "ok"
        assert body["pipeline_ready"] is True
        assert body["gradium_configured"] is False
        assert body["glossary_entries_count"] > 50
        assert "finance_bank" in body["available_domains"]

        ex_res = client.get("/api/examples")
        assert ex_res.status_code == 200
        ex = ex_res.json()
        assert len(ex["passages"]) == 30
        assert len(ex["conversations"]) == 10


def test_analyze_endpoint_validation_and_singleton_pipeline(tmp_path: Path) -> None:
    app = create_app(_make_test_settings(tmp_path))

    with TestClient(app) as client:
        svc_before = app.state.pipeline_service

        res = client.post(
            "/api/analyze",
            json={
                "text": "Dr. Mehta | 06/12/2026 | Paid ₹12,500 Dr. | Tab. Azithro 500mg BD",
                "locale": "en-IN",
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert data["predicted_domain"] == "finance_bank"
        assert data["confidence"] > 0.5
        assert len(data["top_domain_probabilities"]) >= 3
        assert data["overall_risk_score"] > 0.5
        assert len(data["high_risk_tokens"]) >= 1
        assert "Doctor Mehta" in data["spoken_script"]
        assert "6th December 2026" in data["spoken_script"]
        assert "twelve thousand five hundred rupees debit" in data["spoken_script"]
        assert "Tablet Azithromycin five hundred milligrams twice daily" in data["spoken_script"]
        assert '<break time="' in data["ssml_script"]
        assert "Azithro" in data["pronunciation_hints"]
        assert "12500" in data["critical_entities"]
        assert data["history_id"]
        assert data["created_at"]

        # Verify pipeline instance was reused without re-creating/retraining
        assert app.state.pipeline_service is svc_before

        # Locale + domain_override support
        us_res = client.post(
            "/api/analyze",
            json={
                "text": "Due 06/12/2026 for $40.70.",
                "locale": "en-US",
                "domain_override": "travel_booking",
            },
        )
        assert us_res.status_code == 200
        assert us_res.json()["resolved_domain"] == "travel_booking"
        assert "12th June 2026" in us_res.json()["spoken_script"]

        # Input validation errors (blank text, invalid locale, unknown domain)
        assert client.post("/api/analyze", json={"text": "   "}).status_code == 422
        assert client.post("/api/analyze", json={"text": "Hello", "locale": "fr-FR"}).status_code == 422
        assert client.post("/api/analyze", json={"text": "Hello", "domain_override": "unknown"}).status_code == 422


def test_glossary_persistence_and_rag_integration(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    app1 = create_app(settings)

    with TestClient(app1) as client1:
        list_res = client1.get("/api/glossary", params={"domain": "medical_rx", "q": "BID"})
        assert list_res.status_code == 200
        built_in_bd = next(
            item for item in list_res.json()["entries"] if item["id"] == "med_bd"
        )
        assert built_in_bd["term"] == "BD"
        assert built_in_bd["spoken_form"] == "twice daily"
        assert built_in_bd["source"] == "built_in"

        # Built-in entries cannot be edited or deleted through user-facing endpoints
        assert (
            client1.put(
                "/api/glossary/med_bd",
                json={"term": "BD", "spoken_form": "hacked", "domain": "medical_rx"},
            ).status_code
            == 403
        )
        assert client1.delete("/api/glossary/med_bd").status_code == 403

        add_res = client1.post(
            "/api/glossary",
            json={
                "term": "TensorTonic",
                "aliases": ["TTonic"],
                "spoken_form": "Tensor Tonic",
                "phonetic_hint": "ten-sor ton-ik",
                "domain": "code_cli_api",
            },
        )
        assert add_res.status_code == 201
        created = add_res.json()["entry"]
        assert created["source"] == "user_custom"
        assert created["term"] == "TensorTonic"
        assert created["aliases"] == ["TTonic"]
        assert created["created_at"]
        assert created["updated_at"]

        # Duplicate user-defined term (including case variants) must be rejected with 409
        dup_res = client1.post(
            "/api/glossary",
            json={
                "term": "tensortonic",
                "spoken_form": "Duplicate",
                "domain": "code_cli_api",
            },
        )
        assert dup_res.status_code == 409

        # RAG index updated immediately
        analyze_res = client1.post("/api/analyze", json={"text": "Submit on TensorTonic today."})
        assert analyze_res.status_code == 200
        assert "Tensor Tonic" in analyze_res.json()["spoken_script"]
        assert analyze_res.json()["pronunciation_hints"].get("TensorTonic") == "ten-sor ton-ik"

        # SQLite is the sole store for custom pronunciations (JSON file not required)
        assert not settings.custom_glossary_path.exists()

    # Restart app with same SQLite DB to confirm persistence and RAG rebuild
    app2 = create_app(settings)
    with TestClient(app2) as client2:
        custom_res = client2.get("/api/glossary", params={"source": "user_custom"})
        assert custom_res.status_code == 200
        items = custom_res.json()["entries"]
        assert len(items) == 1
        assert items[0]["term"] == "TensorTonic"
        assert items[0]["created_at"] == created["created_at"]

        # Built-in entries remain intact after restart
        assert any(
            item["id"] == "med_bd"
            for item in client2.get("/api/glossary", params={"source": "built_in"}).json()["entries"]
        )

        # Updating custom entry updates index and refuses collision with another custom term
        client2.post(
            "/api/glossary",
            json={"term": "OldTerm", "spoken_form": "Old Term", "domain": "names_places"},
        )
        conflict_put = client2.put(
            f"/api/glossary/{items[0]['id']}",
            json={"term": "oldterm", "spoken_form": "Conflict", "domain": "names_places"},
        )
        assert conflict_put.status_code == 409

        put_res = client2.put(
            f"/api/glossary/{items[0]['id']}",
            json={
                "term": "NewTerm",
                "spoken_form": "New Tonic Term",
                "phonetic_hint": "nyoo ton-ik term",
                "domain": "code_cli_api",
            },
        )
        assert put_res.status_code == 200
        assert put_res.json()["entry"]["term"] == "NewTerm"
        assert put_res.json()["entry"]["spoken_form"] == "New Tonic Term"

        after_update = client2.post("/api/analyze", json={"text": "Run NewTerm check."})
        assert after_update.status_code == 200
        assert "New Tonic Term" in after_update.json()["spoken_script"]

        del_res = client2.delete(f"/api/glossary/{items[0]['id']}")
        assert del_res.status_code == 200
        after_delete = client2.post("/api/analyze", json={"text": "Run NewTerm check."})
        assert "New Tonic Term" not in after_delete.json()["spoken_script"]


def test_synthesize_runs_and_audio_with_mocked_gradium(tmp_path: Path, monkeypatch) -> None:
    # 1. Missing API key returns 503 cleanly
    monkeypatch.delenv("GRADIUM_API_KEY", raising=False)
    monkeypatch.delenv("GRADIUM_API", raising=False)
    settings_no_key = _make_test_settings(tmp_path / "nokey")
    with TestClient(create_app(settings_no_key)) as client_no_key:
        r503 = client_no_key.post("/api/synthesize", json={"text": "Account ending 4471."})
        assert r503.status_code == 503

    # 2. Mocked Gradium synthesis + ASR round-trip with key set
    monkeypatch.setenv("GRADIUM_API_KEY", "fake_server_side_key_never_leaked")
    settings = _make_test_settings(tmp_path / "withkey")

    with TestClient(create_app(settings)) as client:
        health_body = client.get("/api/health").json()
        assert health_body["gradium_configured"] is True
        assert "fake_server_side_key" not in str(health_body)

        mock_tts_enh = TTSResponse(audio_bytes=b"RIFFenhwav", session_id="sess_enh_1", residency="us", status_code=200)
        mock_tts_raw = TTSResponse(audio_bytes=b"RIFFrawwav", session_id="sess_raw_1", residency="us", status_code=200)

        with patch("backend.services.gradium_service.GradiumClientWrapper") as mock_cls:
            mock_inst = MagicMock()
            mock_inst.synthesize.side_effect = [mock_tts_enh, mock_tts_raw]
            mock_inst.transcribe.side_effect = ["Account ending 4471.", "Account ending 4,479."]
            mock_cls.return_value = mock_inst

            syn_res = client.post(
                "/api/synthesize",
                json={"text": "Account ending 4471.", "include_raw_ab": True},
            )
            assert syn_res.status_code == 200
            syn = syn_res.json()
            assert syn["enhanced_session_id"] == "sess_enh_1"
            assert syn["raw_session_id"] == "sess_raw_1"
            assert syn["enhanced_eval"]["entity_preservation"] == 1.0
            assert syn["raw_eval"]["entity_preservation"] == 0.0
            assert syn["finding"]["Gradium session ID"] == "sess_raw_1"
            assert "fake_server_side_key" not in syn_res.text

        # Audio streaming & SQLite run history
        enh_audio = client.get(syn["enhanced_audio_url"])
        raw_audio = client.get(syn["raw_audio_url"])
        assert enh_audio.status_code == 200 and enh_audio.content == b"RIFFenhwav"
        assert enh_audio.headers.get("x-content-type-options") == "nosniff"
        assert raw_audio.status_code == 200 and raw_audio.content == b"RIFFrawwav"
        assert client.get(f"/api/audio/{syn['run_id']}/invalid").status_code == 400
        assert syn["selected_attempt"] == "initial"

        runs_res = client.get("/api/runs")
        assert runs_res.status_code == 200
        assert runs_res.json()["total"] == 1
        assert runs_res.json()["runs"][0]["id"] == syn["run_id"]

        # Retry triggered and retry result selected
        with patch("backend.services.gradium_service.GradiumClientWrapper") as mock_cls:
            mock_inst = MagicMock()
            mock_inst.synthesize.side_effect = [
                TTSResponse(audio_bytes=b"RIFFinit", session_id="s_i", residency="us", status_code=200),
                TTSResponse(audio_bytes=b"RIFFretry", session_id="s_r", residency="us", status_code=200),
            ]
            mock_inst.transcribe.side_effect = ["Account ending 4479.", "Account ending 4471."]
            mock_cls.return_value = mock_inst

            retry_res = client.post(
                "/api/synthesize",
                json={"text": "Account ending 4471.", "include_raw_ab": False, "enable_retry": True},
            )
            assert retry_res.status_code == 200
            rbody = retry_res.json()
            assert rbody["retry_triggered"] is True
            assert rbody["selected_attempt"] == "retry"
            assert rbody["enhanced_session_id"] == "s_r"
            assert rbody["initial_eval"]["entity_preservation"] == 0.0
            assert rbody["retry_eval"]["entity_preservation"] == 1.0

        # Invalid non-WAV response -> 502; Timeout -> 504
        with patch("backend.services.gradium_service.GradiumClientWrapper") as mock_cls:
            mock_inst = MagicMock()
            mock_inst.synthesize.return_value = TTSResponse(audio_bytes=b"NOT_WAV", session_id="bad", residency="us", status_code=200)
            mock_inst.transcribe.return_value = "Account ending 4471."
            mock_cls.return_value = mock_inst
            assert client.post("/api/synthesize", json={"text": "Account ending 4471."}).status_code == 502

        with patch("backend.services.gradium_service.GradiumClientWrapper") as mock_cls:
            mock_inst = MagicMock()
            mock_inst.synthesize.side_effect = requests.Timeout("timed out")
            mock_cls.return_value = mock_inst
            assert client.post("/api/synthesize", json={"text": "Account ending 4471."}).status_code == 504


def test_session_history_crud_and_restart_persistence(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GRADIUM_API_KEY", "fake_server_side_key_for_history")
    settings = _make_test_settings(tmp_path)
    app1 = create_app(settings)

    with TestClient(app1) as client1:
        a_res = client1.post(
            "/api/analyze",
            json={"text": "Paid ₹12,500 on 06/12/2026.", "locale": "en-IN"},
        )
        assert a_res.status_code == 200
        analyze_id = a_res.json()["history_id"]
        assert analyze_id

        # Re-hydrating a saved session with save_history=False should not add another row
        rehydrate_res = client1.post(
            "/api/analyze",
            json={"text": "Paid ₹12,500 on 06/12/2026.", "locale": "en-IN", "save_history": False},
        )
        assert rehydrate_res.status_code == 200
        assert rehydrate_res.json()["history_id"] is None

        with patch("backend.services.gradium_service.GradiumClientWrapper") as mock_cls:
            mock_inst = MagicMock()
            mock_inst.synthesize.side_effect = [
                TTSResponse(audio_bytes=b"RIFFenh_hist", session_id="s_hist_e", residency="us", status_code=200),
                TTSResponse(audio_bytes=b"RIFFraw_hist", session_id="s_hist_r", residency="us", status_code=200),
            ]
            mock_inst.transcribe.side_effect = ["Account ending 4471.", "Account ending 4471."]
            mock_cls.return_value = mock_inst

            s_res = client1.post(
                "/api/synthesize",
                json={"text": "Account ending 4471.", "include_raw_ab": True},
            )
            assert s_res.status_code == 200
            synth_id = s_res.json()["run_id"]

        all_hist = client1.get("/api/history")
        assert all_hist.status_code == 200
        assert all_hist.json()["total"] == 2

        only_analyze = client1.get("/api/history", params={"mode": "analyze"})
        assert only_analyze.status_code == 200
        assert only_analyze.json()["total"] == 1
        row_a = only_analyze.json()["runs"][0]
        assert row_a["id"] == analyze_id
        assert row_a["input_text"] == "Paid ₹12,500 on 06/12/2026."
        assert row_a["locale"] == "en-IN"
        assert row_a["domain"] == "finance_bank"
        assert row_a["enhanced_audio_url"] is None
        assert row_a["created_at"]

        get_synth = client1.get(f"/api/history/{synth_id}")
        assert get_synth.status_code == 200
        assert get_synth.json()["enhanced_audio_url"] == f"/api/audio/{synth_id}/enhanced"
        assert get_synth.json()["raw_audio_url"] == f"/api/audio/{synth_id}/raw"

    # Restart app and verify history + audio reference survive
    app2 = create_app(settings)
    with TestClient(app2) as client2:
        hist_after = client2.get("/api/history")
        assert hist_after.status_code == 200
        assert hist_after.json()["total"] == 2

        audio_after = client2.get(f"/api/audio/{synth_id}/enhanced")
        assert audio_after.status_code == 200
        assert audio_after.content == b"RIFFenh_hist"

        del_res = client2.delete(f"/api/history/{synth_id}")
        assert del_res.status_code == 200
        assert del_res.json()["deleted"] is True
        assert del_res.json()["id"] == synth_id
        assert client2.get(f"/api/history/{synth_id}").status_code == 404
        assert client2.get(f"/api/audio/{synth_id}/enhanced").status_code == 404
        assert client2.get("/api/history").json()["total"] == 1
