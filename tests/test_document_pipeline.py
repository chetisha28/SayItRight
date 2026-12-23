"""Comprehensive tests for multi-format document extraction, OCR, validation, and processing."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import docx
import pymupdf
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.config import REPO_ROOT, Settings
from backend.main import create_app
from src.gradium_pipeline import TTSResponse


def _make_doc_test_settings(
    tmp_path: Path,
    *,
    max_upload_bytes: int = 15 * 1024 * 1024,
    max_pdf_pages: int = 25,
    max_images_per_upload: int = 10,
    retention_seconds: int = 1800,
) -> Settings:
    return Settings(
        repo_root=REPO_ROOT,
        env_path=tmp_path / "missing.env",
        data_dir=REPO_ROOT / "data",
        artifacts_dir=tmp_path / "artifacts",
        db_path=tmp_path / "artifacts" / "sayitright.db",
        custom_glossary_path=tmp_path / "artifacts" / "custom_pronunciations.json",
        audio_dir=tmp_path / "artifacts" / "audio_runs",
        temp_docs_dir=tmp_path / "artifacts" / "temp_documents",
        max_upload_bytes=max_upload_bytes,
        max_pdf_pages=max_pdf_pages,
        max_images_per_upload=max_images_per_upload,
        document_retention_seconds=retention_seconds,
    )


def _render_text_image_bytes(
    lines: list[str],
    *,
    fmt: str = "PNG",
    size: tuple[int, int] = (1100, 320),
    line_y_positions: list[int] | None = None,
    font_size: int = 28,
) -> bytes:
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    ys = line_y_positions or [32 + i * 52 for i in range(len(lines))]
    for text, y in zip(lines, ys):
        draw.text((30, y), text, fill="black", font_size=font_size)
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.save(buf, format=fmt, quality=95)
    else:
        img.save(buf, format=fmt)
    return buf.getvalue()


def _build_text_pdf_bytes(pages_text: list[str]) -> bytes:
    doc = pymupdf.open()
    for content in pages_text:
        page = doc.new_page(width=595, height=842)
        page.insert_text((50, 72), content, fontsize=12)
    return doc.tobytes()


def _build_table_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((50, 55), "Clinic Statement #INV-2026-01", fontsize=13)

    # Draw bordered 3x3 table so PyMuPDF find_tables() detects cell layout cleanly
    x0, y0 = 50, 90
    col_widths = [180, 120, 160]
    row_h = 34
    rows = [
        ["Medicine", "Dosage", "Amount"],
        ["Tab. Azithro", "500mg BD", "Rs. 450"],
        ["Consultation", "1 visit", "Rs. 1,200"],
    ]
    for r_idx, row in enumerate(rows):
        y = y0 + r_idx * row_h
        x = x0
        for c_idx, cell in enumerate(row):
            w = col_widths[c_idx]
            rect = pymupdf.Rect(x, y, x + w, y + row_h)
            page.draw_rect(rect, color=(0, 0, 0), width=1)
            page.insert_text((x + 8, y + 22), cell, fontsize=11)
            x += w
    return doc.tobytes()


def _build_scanned_pdf_bytes(img_bytes: bytes) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=900, height=340)
    page.insert_image(page.rect, stream=img_bytes)
    return doc.tobytes()


def _build_docx_bytes() -> bytes:
    d = docx.Document()
    d.add_heading("Patient Summary", level=1)
    d.add_paragraph("Dr. Mehta advised Tab. Azithro 500mg BD on 06/12/2026.")
    d.add_heading("Billing Details", level=2)
    tbl = d.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Description"
    tbl.cell(0, 1).text = "Fee"
    tbl.cell(1, 0).text = "Lab Panel"
    tbl.cell(1, 1).text = "Rs. 2,500"
    d.add_paragraph("Paid on 06/12/2026.")
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def test_pdf_text_tables_and_page_selection_workflow(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GRADIUM_API_KEY", "fake_doc_key")
    settings = _make_doc_test_settings(tmp_path)
    pdf_bytes = _build_text_pdf_bytes(
        [
            "Page one receipt: Paid Rs. 12,500 on 06/12/2026.",
            "Page two prescription: Take Tab. Azithro 500mg BD.",
        ]
    )

    with TestClient(create_app(settings)) as client:
        ext = client.post(
            "/api/documents/extract",
            files=[("files", ("medical_bill.pdf", pdf_bytes, "application/pdf"))],
        )
        assert ext.status_code == 200
        body = ext.json()
        doc_id = body["document_id"]
        assert body["file_type"] == "pdf"
        assert body["status"] == "ready"
        assert len(body["sections"]) == 2
        assert body["sections"][0]["label"] == "Page 1"
        assert "12,500" in body["sections"][0]["text"]
        assert "500mg BD" in body["sections"][1]["text"]

        # Temp preview image & original PDF served without leaking server filesystem paths
        assert str(tmp_path) not in ext.text
        prev = client.get(body["sections"][0]["preview_url"])
        assert prev.status_code == 200 and prev.headers["content-type"] == "image/png"
        orig = client.get(body["file_url"])
        assert orig.status_code == 200 and orig.headers["content-type"] == "application/pdf"

        # Process only Page 2 with user edit + mocked Gradium audio synthesis
        proc = client.post(
            "/api/documents/process",
            json={
                "document_id": doc_id,
                "sections": [
                    {"index": 1, "label": "Page 1", "text": body["sections"][0]["text"]},
                    {"index": 2, "label": "Page 2", "text": "Rx: Take Tab. Azithro 500mg BD after meals."},
                ],
                "selected_indices": [2],
                "locale": "en-IN",
            },
        )
        assert proc.status_code == 200
        pdata = proc.json()
        assert len(pdata["sections"]) == 1
        assert pdata["sections"][0]["label"] == "Page 2"
        assert "twice daily" in pdata["sections"][0]["spoken_script"]

        with patch("backend.services.gradium_service.GradiumClientWrapper") as mock_cls:
            mock_inst = MagicMock()
            mock_inst.synthesize.return_value = TTSResponse(
                audio_bytes=b"RIFFdocwav", session_id="s_doc_1", residency="us", status_code=200
            )
            mock_inst.transcribe.return_value = "Edited Tablet Azithromycin 500 milligrams twice daily."
            mock_cls.return_value = mock_inst

            syn = client.post(
                "/api/synthesize",
                json={"text": pdata["sections"][0]["original_text"], "include_raw_ab": False},
            )
            assert syn.status_code == 200
            assert syn.json()["enhanced_audio_url"].startswith("/api/audio/")

        # Delete temp document cleanly
        del_res = client.delete(f"/api/documents/{doc_id}")
        assert del_res.status_code == 200 and del_res.json()["deleted"] is True
        assert client.get(f"/api/documents/{doc_id}").status_code == 404

        # PDF with structured table preserves row/column content
        table_pdf = _build_table_pdf_bytes()
        tab_ext = client.post(
            "/api/documents/extract",
            files=[("files", ("statement_table.pdf", table_pdf, "application/pdf"))],
        )
        assert tab_ext.status_code == 200
        tab_text = tab_ext.json()["extracted_text"]
        assert "Tab. Azithro" in tab_text
        assert "500mg BD" in tab_text
        assert "1,200" in tab_text


def test_scanned_pdf_and_image_ocr_single_multiparagraph_and_screenshot(tmp_path: Path) -> None:
    settings = _make_doc_test_settings(tmp_path)

    # Scanned PDF containing rendered financial text (no selectable text layer)
    scanned_png = _render_text_image_bytes(
        ["Invoice #1042 Total Rs. 12,500 on 06/12/2026"],
        fmt="PNG",
        size=(1100, 180),
        line_y_positions=[55],
    )
    scanned_pdf = _build_scanned_pdf_bytes(scanned_png)

    # Multi-paragraph JPEG photo
    multi_para_jpg = _render_text_image_bytes(
        [
            "Paragraph 1: Dr. Mehta confirmed booking #AI-302.",
            "Paragraph 2: Pay Rs. 8,450 before 14/08/2026.",
        ],
        fmt="JPEG",
        size=(1150, 320),
        line_y_positions=[35, 190],
    )

    # WEBP screenshot
    screenshot_webp = _render_text_image_bytes(
        ["Account ending 4471 balance is $250.75 today."],
        fmt="WEBP",
        size=(1100, 180),
        line_y_positions=[55],
    )

    with TestClient(create_app(settings)) as client:
        # 1. Scanned PDF falls back to OCR automatically
        sc_res = client.post(
            "/api/documents/extract",
            files=[("files", ("scanned_invoice.pdf", scanned_pdf, "application/pdf"))],
        )
        assert sc_res.status_code == 200
        sc = sc_res.json()
        assert sc["sections"][0]["extraction_method"] == "ocr"
        assert "1042" in sc["extracted_text"]
        assert "12,500" in sc["extracted_text"]
        assert "06/12/2026" in sc["extracted_text"]

        # 2. Multi-image upload (multi-paragraph JPG + WEBP screenshot together)
        img_res = client.post(
            "/api/documents/extract",
            files=[
                ("files", ("photo_notes.jpg", multi_para_jpg, "image/jpeg")),
                ("files", ("bank_screen.webp", screenshot_webp, "image/webp")),
            ],
        )
        assert img_res.status_code == 200
        idata = img_res.json()
        assert idata["file_type"] == "image"
        assert len(idata["sections"]) == 2
        p1_pos = idata["sections"][0]["text"].find("Paragraph 1")
        p2_pos = idata["sections"][0]["text"].find("Paragraph 2")
        assert p1_pos != -1 and p2_pos != -1 and p1_pos < p2_pos
        assert "8,450" in idata["sections"][0]["text"]
        assert "4471" in idata["sections"][1]["text"]
        assert "250.75" in idata["sections"][1]["text"]

        # Process extracted OCR images through SayItRightPipeline
        proc = client.post(
            "/api/documents/process",
            json={"document_id": idata["document_id"], "locale": "en-IN"},
        )
        assert proc.status_code == 200
        assert len(proc.json()["sections"]) == 2
        assert "four four seven one" in proc.json()["sections"][1]["spoken_script"]


def test_docx_txt_and_low_confidence_ocr_warning(tmp_path: Path) -> None:
    settings = _make_doc_test_settings(tmp_path)
    docx_bytes = _build_docx_bytes()
    txt_bytes = "Paid $40.70 on 06/12/2026.\nRef: TXN-9910.\n".encode("utf-8")

    with TestClient(create_app(settings)) as client:
        # DOCX preserves headings, paragraphs, and table cells in order
        d_res = client.post(
            "/api/documents/extract",
            files=[
                (
                    "files",
                    (
                        "summary.docx",
                        docx_bytes,
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    ),
                )
            ],
        )
        assert d_res.status_code == 200
        dbody = d_res.json()
        assert dbody["file_type"] == "docx"
        assert len(dbody["sections"]) == 2
        assert "Azithro 500mg BD" in dbody["extracted_text"]
        assert "Lab Panel | Rs. 2,500" in dbody["extracted_text"]

        # TXT preserves numbers & symbols directly
        t_res = client.post(
            "/api/documents/extract",
            files=[("files", ("receipt.txt", txt_bytes, "text/plain"))],
        )
        assert t_res.status_code == 200
        assert "$40.70" in t_res.json()["extracted_text"]
        assert "TXN-9910" in t_res.json()["extracted_text"]

        t_proc = client.post(
            "/api/documents/process",
            json={"document_id": t_res.json()["document_id"], "locale": "en-US"},
        )
        assert t_proc.status_code == 200
        assert "12th June 2026" in t_proc.json()["analysis"]["spoken_script"]

        # Low-confidence OCR warns the user explicitly
        valid_png = _render_text_image_bytes(["Unclear dose 5mg"], fmt="PNG")
        app_ref = client.app
        doc_svc = app_ref.state.document_service  # type: ignore[attr-defined]
        with patch.object(
            doc_svc.ocr_service,
            "_get_engine",
            return_value=lambda arr: (
                [[[[10.0, 10.0], [200.0, 10.0], [200.0, 40.0], [10.0, 40.0]], "Unclear dose 5mg", 0.55]],
                None,
            ),
        ):
            low_res = client.post(
                "/api/documents/extract",
                files=[("files", ("blurry.png", valid_png, "image/png"))],
            )
            assert low_res.status_code == 200
            assert low_res.json()["status"] == "warning"
            assert any("blurry" in w.lower() for w in low_res.json()["warnings"])


def test_validation_errors_limits_and_empty_or_corrupted_files(tmp_path: Path) -> None:
    settings = _make_doc_test_settings(
        tmp_path,
        max_upload_bytes=1024 * 200,
        max_pdf_pages=2,
        max_images_per_upload=2,
    )

    with TestClient(create_app(settings)) as client:
        # 1. Empty 0-byte file -> 400
        assert (
            client.post(
                "/api/documents/extract",
                files=[("files", ("empty.txt", b"", "text/plain"))],
            ).status_code
            == 400
        )

        # 2. Blank TXT -> status "empty", and process refuses empty text with 422
        blank_res = client.post(
            "/api/documents/extract",
            files=[("files", ("blank.txt", b"   \n\t  ", "text/plain"))],
        )
        assert blank_res.status_code == 200
        assert blank_res.json()["status"] == "empty"
        assert (
            client.post(
                "/api/documents/process",
                json={"document_id": blank_res.json()["document_id"], "locale": "en-IN"},
            ).status_code
            == 422
        )

        # 3. Corrupted PDF, DOCX, and image -> 400
        assert (
            client.post(
                "/api/documents/extract",
                files=[("files", ("bad.pdf", b"%PDF-corrupt-bytes", "application/pdf"))],
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/documents/extract",
                files=[("files", ("bad.docx", b"PKnotazip", "application/octet-stream"))],
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/documents/extract",
                files=[("files", ("bad.png", b"\x89PNG\r\n\x1a\nbad", "image/png"))],
            ).status_code
            == 400
        )

        # 4. Unsupported extension & spoofed image extension -> 400
        assert (
            client.post(
                "/api/documents/extract",
                files=[("files", ("script.exe", b"MZ...", "application/octet-stream"))],
            ).status_code
            == 400
        )
        png_bytes = _render_text_image_bytes(["Hello"], fmt="PNG")
        assert (
            client.post(
                "/api/documents/extract",
                files=[("files", ("spoofed.jpg", png_bytes, "image/jpeg"))],
            ).status_code
            == 400
        )

        # 5. Oversized file (> 200 KB test limit) -> 400
        big_txt = b"A" * (250 * 1024)
        assert (
            client.post(
                "/api/documents/extract",
                files=[("files", ("huge.txt", big_txt, "text/plain"))],
            ).status_code
            == 400
        )

        # 6. PDF page limit exceeded (3 pages > 2 max) -> 400
        too_many_pages = _build_text_pdf_bytes(["P1", "P2", "P3"])
        assert (
            client.post(
                "/api/documents/extract",
                files=[("files", ("long.pdf", too_many_pages, "application/pdf"))],
            ).status_code
            == 400
        )

        # 7. Too many images (> 2 max) -> 400
        assert (
            client.post(
                "/api/documents/extract",
                files=[
                    ("files", ("a.png", png_bytes, "image/png")),
                    ("files", ("b.png", png_bytes, "image/png")),
                    ("files", ("c.png", png_bytes, "image/png")),
                ],
            ).status_code
            == 400
        )
