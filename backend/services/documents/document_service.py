"""Document ingestion, temporary retention management, and ML/NLP processing integration."""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from typing import Literal
from uuid import uuid4

from backend.config import Settings
from backend.schemas import AnalyzeResponse
from backend.services.documents.docx_service import DOCXExtractionService
from backend.services.documents.ocr_service import ImageOCRService
from backend.services.documents.pdf_service import ExtractedSection, PDFExtractionService
from backend.services.documents.txt_service import TXTExtractionService
from backend.services.documents.validator import DocumentValidationError, DocumentValidator
from backend.services.pipeline_service import PipelineService

_DOC_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{8,64}$")

ExtractionStatus = Literal["ready", "warning", "empty"]


class DocumentExtractionError(RuntimeError):
    """Raised when document extraction fails unexpectedly."""


class DocumentNotFoundError(KeyError):
    """Raised when a temporary document ID does not exist or has expired."""


@dataclass
class StoredSectionMeta:
    index: int
    label: str
    text: str
    extraction_method: str
    confidence: float | None
    warnings: list[str]
    preview_filename: str | None = None
    preview_media_type: str | None = None


@dataclass
class StoredDocumentRecord:
    document_id: str
    filename: str
    file_type: str
    created_at: datetime
    expires_at: datetime
    status: ExtractionStatus
    extracted_text: str
    sections: list[StoredSectionMeta] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    original_files: list[tuple[str, str]] = field(default_factory=list)


def _split_long_section(text: str, limit: int = 9000) -> list[str]:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return [cleaned]
    chunks: list[str] = []
    remaining = cleaned
    while len(remaining) > limit:
        cut = remaining.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = remaining.rfind(". ", 0, limit)
        if cut < limit // 2:
            cut = remaining.rfind(" ", 0, limit)
        if cut <= 0:
            cut = limit
        chunks.append(remaining[: cut + 1].strip())
        remaining = remaining[cut + 1 :].strip()
    if remaining:
        chunks.append(remaining)
    return chunks


class DocumentService:
    """Handles upload validation, multi-format extraction, temp storage, and pipeline integration."""

    def __init__(
        self,
        settings: Settings,
        pipeline_service: PipelineService,
        ocr_service: ImageOCRService | None = None,
    ) -> None:
        self.settings = settings
        self.pipeline_service = pipeline_service
        self.validator = DocumentValidator(
            max_upload_bytes=settings.max_upload_bytes,
            max_images_per_upload=settings.max_images_per_upload,
        )
        self.ocr_service = ocr_service or ImageOCRService()
        self.pdf_service = PDFExtractionService(
            ocr_service=self.ocr_service,
            max_pages=settings.max_pdf_pages,
        )
        self.docx_service = DOCXExtractionService()
        self.txt_service = TXTExtractionService()

        self._lock = Lock()
        self._records: dict[str, StoredDocumentRecord] = {}
        self.settings.temp_docs_dir.mkdir(parents=True, exist_ok=True)
        self._cleanup_orphaned_temp_dirs()

    def _cleanup_orphaned_temp_dirs(self) -> None:
        if not self.settings.temp_docs_dir.exists():
            return
        cutoff = datetime.now(timezone.utc).timestamp() - self.settings.document_retention_seconds
        for child in self.settings.temp_docs_dir.iterdir():
            if child.is_dir():
                try:
                    if child.stat().st_mtime < cutoff:
                        shutil.rmtree(child, ignore_errors=True)
                except OSError:
                    pass

    def purge_expired(self) -> None:
        now = datetime.now(timezone.utc)
        expired_ids: list[str] = []
        with self._lock:
            for doc_id, rec in self._records.items():
                if rec.expires_at <= now:
                    expired_ids.append(doc_id)
            for doc_id in expired_ids:
                self._records.pop(doc_id, None)

        for doc_id in expired_ids:
            doc_dir = (self.settings.temp_docs_dir / doc_id).resolve()
            if doc_dir.parent == self.settings.temp_docs_dir.resolve() and doc_dir.exists():
                shutil.rmtree(doc_dir, ignore_errors=True)

    def clear_all_temp_files(self) -> None:
        with self._lock:
            doc_ids = list(self._records.keys())
            self._records.clear()
        for doc_id in doc_ids:
            doc_dir = (self.settings.temp_docs_dir / doc_id).resolve()
            if doc_dir.parent == self.settings.temp_docs_dir.resolve() and doc_dir.exists():
                shutil.rmtree(doc_dir, ignore_errors=True)

    def extract_uploads(self, files: list[tuple[str | None, bytes]]) -> StoredDocumentRecord:
        self.purge_expired()
        validated = self.validator.validate_batch(files)

        primary = validated[0]
        kind = primary.kind
        doc_id = uuid4().hex[:16]
        doc_dir = self.settings.temp_docs_dir / doc_id
        doc_dir.mkdir(parents=True, exist_ok=True)

        warnings: list[str] = []
        sections: list[ExtractedSection] = []
        display_filename = (
            primary.filename
            if len(validated) == 1
            else f"{primary.filename} (+{len(validated) - 1} more)"
        )
        original_files: list[tuple[str, str]] = []

        try:
            for idx, item in enumerate(validated, start=1):
                safe_store_name = f"orig_{idx}{item.extension}"
                (doc_dir / safe_store_name).write_bytes(item.content)
                media = self._media_type_for_ext(item.extension)
                original_files.append((safe_store_name, media))

            if kind == "pdf":
                pdf_res = self.pdf_service.extract(primary.content, filename=primary.filename)
                sections = pdf_res.sections
                warnings.extend(pdf_res.warnings)
            elif kind == "image":
                for idx, item in enumerate(validated, start=1):
                    label = item.filename if len(validated) == 1 else f"Image {idx}: {item.filename}"
                    ocr_res = self.ocr_service.extract_text(item.content, source_label=label)
                    warnings.extend(ocr_res.warnings)
                    sections.append(
                        ExtractedSection(
                            index=idx,
                            label=f"Image {idx}" if len(validated) > 1 else "Uploaded Image",
                            text=ocr_res.text,
                            extraction_method="ocr" if ocr_res.text else "empty",
                            confidence=ocr_res.avg_confidence,
                            warnings=ocr_res.warnings,
                            preview_bytes=item.content,
                            preview_media_type=self._media_type_for_ext(item.extension),
                        )
                    )
            elif kind == "docx":
                sections = self.docx_service.extract(primary.content, filename=primary.filename)
                if not sections:
                    warnings.append(f"No readable text was found inside '{primary.filename}'.")
            elif kind == "txt":
                sections = self.txt_service.extract(primary.content, filename=primary.filename)
                if not sections:
                    warnings.append(f"'{primary.filename}' contains no readable text.")

            section_metas: list[StoredSectionMeta] = []
            for sec in sections:
                preview_name: str | None = None
                if sec.preview_bytes:
                    ext = ".png" if sec.preview_media_type == "image/png" else ".bin"
                    if sec.preview_media_type == "image/jpeg":
                        ext = ".jpg"
                    elif sec.preview_media_type == "image/webp":
                        ext = ".webp"
                    preview_name = f"preview_{sec.index}{ext}"
                    (doc_dir / preview_name).write_bytes(sec.preview_bytes)

                section_metas.append(
                    StoredSectionMeta(
                        index=sec.index,
                        label=sec.label,
                        text=sec.text,
                        extraction_method=sec.extraction_method,
                        confidence=sec.confidence,
                        warnings=list(sec.warnings),
                        preview_filename=preview_name,
                        preview_media_type=sec.preview_media_type,
                    )
                )

            combined = "\n\n".join(s.text for s in section_metas if s.text.strip()).strip()
            unique_warnings = list(dict.fromkeys(w for w in warnings if w))

            if not combined:
                status: ExtractionStatus = "empty"
                if not unique_warnings:
                    unique_warnings.append(
                        "We couldn't find readable text in this file. Try a clearer file or paste the text directly."
                    )
            elif unique_warnings:
                status = "warning"
            else:
                status = "ready"

            now = datetime.now(timezone.utc)
            record = StoredDocumentRecord(
                document_id=doc_id,
                filename=display_filename,
                file_type=kind,
                created_at=now,
                expires_at=now + timedelta(seconds=self.settings.document_retention_seconds),
                status=status,
                extracted_text=combined,
                sections=section_metas,
                warnings=unique_warnings,
                original_files=original_files,
            )

            with self._lock:
                self._records[doc_id] = record
            return record
        except DocumentValidationError:
            shutil.rmtree(doc_dir, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(doc_dir, ignore_errors=True)
            raise DocumentExtractionError(
                "We couldn't read that file cleanly. Please try another file or copy and paste the text instead."
            ) from exc

    def get_document(self, document_id: str) -> StoredDocumentRecord:
        self.purge_expired()
        if not _DOC_ID_RE.match(document_id):
            raise DocumentNotFoundError(document_id)
        with self._lock:
            rec = self._records.get(document_id)
        if rec is None:
            raise DocumentNotFoundError(document_id)
        return rec

    def delete_document(self, document_id: str) -> bool:
        if not _DOC_ID_RE.match(document_id):
            return False
        with self._lock:
            existed = self._records.pop(document_id, None) is not None
        doc_dir = (self.settings.temp_docs_dir / document_id).resolve()
        if doc_dir.parent == self.settings.temp_docs_dir.resolve() and doc_dir.exists():
            shutil.rmtree(doc_dir, ignore_errors=True)
            return True
        return existed

    def get_preview_file(self, document_id: str, section_index: int) -> tuple[Path, str]:
        rec = self.get_document(document_id)
        sec = next((s for s in rec.sections if s.index == section_index), None)
        if sec is None or not sec.preview_filename or not sec.preview_media_type:
            raise DocumentNotFoundError(f"{document_id}/{section_index}")
        doc_dir = (self.settings.temp_docs_dir / document_id).resolve()
        candidate = (doc_dir / sec.preview_filename).resolve()
        if candidate.parent != doc_dir or not candidate.exists():
            raise DocumentNotFoundError(f"{document_id}/{section_index}")
        return candidate, sec.preview_media_type

    def get_original_file(self, document_id: str, file_index: int = 1) -> tuple[Path, str, str]:
        rec = self.get_document(document_id)
        if file_index < 1 or file_index > len(rec.original_files):
            raise DocumentNotFoundError(f"{document_id}/file/{file_index}")
        stored_name, media_type = rec.original_files[file_index - 1]
        doc_dir = (self.settings.temp_docs_dir / document_id).resolve()
        candidate = (doc_dir / stored_name).resolve()
        if candidate.parent != doc_dir or not candidate.exists():
            raise DocumentNotFoundError(f"{document_id}/file/{file_index}")
        return candidate, media_type, rec.filename

    def process_document(
        self,
        *,
        document_id: str | None,
        sections_payload: list[tuple[int, str, str]],
        selected_indices: list[int] | None,
        override_text: str | None,
        locale: str,
        domain_override: str | None,
        save_history: bool,
    ) -> dict[str, object]:
        """Run existing SayItRightPipeline.process() across selected/edited document sections."""
        doc_rec: StoredDocumentRecord | None = None
        if document_id:
            doc_rec = self.get_document(document_id)

        target_sections: list[tuple[int, str, str]] = []
        if override_text is not None and override_text.strip():
            target_sections = [(1, "Selected text", override_text.strip())]
        elif sections_payload:
            selected_set = set(selected_indices) if selected_indices else None
            for idx, label, sec_text in sections_payload:
                if selected_set is not None and idx not in selected_set:
                    continue
                if sec_text.strip():
                    target_sections.append((idx, label, sec_text.strip()))
        elif doc_rec is not None:
            selected_set = set(selected_indices) if selected_indices else None
            for sec in doc_rec.sections:
                if selected_set is not None and sec.index not in selected_set:
                    continue
                if sec.text.strip():
                    target_sections.append((sec.index, sec.label, sec.text.strip()))

        if not target_sections:
            raise DocumentValidationError(
                "There is no text to improve yet. Check your file or enter some text first."
            )

        processed_sections: list[dict[str, object]] = []
        combined_orig_parts: list[str] = []
        combined_spoken_parts: list[str] = []
        combined_tts_parts: list[str] = []
        combined_hints: dict[str, str] = {}
        combined_entities: list[str] = []

        first_analysis: AnalyzeResponse | None = None
        for sec_idx, label, raw_sec_text in target_sections:
            chunks = _split_long_section(raw_sec_text)
            chunk_results: list[AnalyzeResponse] = []
            for chunk in chunks:
                _, chunk_analysis = self.pipeline_service.analyze_raw(
                    text=chunk,
                    locale=locale,
                    domain_override=domain_override,
                )
                chunk_results.append(chunk_analysis)
                if first_analysis is None:
                    first_analysis = chunk_analysis

            sec_spoken = " ".join(c.spoken_script for c in chunk_results).strip()
            sec_tts = " ".join(c.tts_script for c in chunk_results).strip()
            sec_hints: dict[str, str] = {}
            sec_entities: list[str] = []
            sec_spans: list[dict[str, str]] = []
            for c in chunk_results:
                sec_hints.update(c.pronunciation_hints)
                sec_entities.extend(c.critical_entities)
                for sp in c.tagged_spans:
                    sec_spans.append(sp.model_dump())

            sec_entities_unique = list(dict.fromkeys(sec_entities))
            combined_orig_parts.append(raw_sec_text)
            combined_spoken_parts.append(sec_spoken)
            combined_tts_parts.append(sec_tts)
            combined_hints.update(sec_hints)
            combined_entities.extend(sec_entities_unique)

            processed_sections.append(
                {
                    "index": sec_idx,
                    "label": label,
                    "original_text": raw_sec_text,
                    "spoken_script": sec_spoken,
                    "tts_script": sec_tts,
                    "resolved_domain": chunk_results[0].resolved_domain,
                    "pronunciation_hints": sec_hints,
                    "critical_entities": sec_entities_unique,
                    "tagged_spans": sec_spans,
                }
            )

        full_original = "\n\n".join(combined_orig_parts).strip()
        full_spoken = "\n\n".join(combined_spoken_parts).strip()
        full_tts = "\n\n".join(combined_tts_parts).strip()
        unique_entities = list(dict.fromkeys(combined_entities))

        assert first_analysis is not None
        summary_analysis = first_analysis.model_copy(
            update={
                "original_text": full_original,
                "spoken_script": full_spoken,
                "tts_script": full_tts,
                "pronunciation_hints": combined_hints,
                "critical_entities": unique_entities,
            }
        )

        history_id: str | None = None
        if save_history:
            rec_id = uuid4().hex[:12]
            created_at = datetime.now(timezone.utc).isoformat()
            self.pipeline_service.db.save_run(
                {
                    "id": rec_id,
                    "created_at": created_at,
                    "mode": f"document_{doc_rec.file_type}" if doc_rec else "document_text",
                    "input_text": full_original,
                    "locale": locale,
                    "domain": first_analysis.resolved_domain,
                    "confidence": first_analysis.confidence,
                    "overall_risk": first_analysis.overall_risk_score,
                    "spoken_script": full_spoken,
                    "tts_script": full_tts,
                    "ssml_script": first_analysis.ssml_script,
                    "critical_entities": unique_entities,
                }
            )
            history_id = rec_id

        return {
            "document_id": document_id,
            "history_id": history_id,
            "filename": doc_rec.filename if doc_rec else "Edited text",
            "file_type": doc_rec.file_type if doc_rec else "text",
            "analysis": summary_analysis,
            "sections": processed_sections,
        }

    @staticmethod
    def _media_type_for_ext(ext: str) -> str:
        return {
            ".pdf": "application/pdf",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
            ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            ".txt": "text/plain; charset=utf-8",
        }.get(ext, "application/octet-stream")
