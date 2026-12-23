"""PDF extraction service supporting selectable text, tables, and scanned-page OCR."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pymupdf

from backend.services.documents.ocr_service import ImageOCRService
from backend.services.documents.validator import DocumentValidationError

ExtractionMethod = Literal["text", "text+tables", "ocr", "empty"]


@dataclass(frozen=True)
class ExtractedSection:
    """Extracted text for a single page, image, or document section."""

    index: int
    label: str
    text: str
    extraction_method: str
    confidence: float | None = None
    warnings: list[str] = field(default_factory=list)
    preview_bytes: bytes | None = None
    preview_media_type: str | None = None


@dataclass(frozen=True)
class PDFExtractionResult:
    """Structured extraction result across all PDF pages."""

    page_count: int
    sections: list[ExtractedSection]
    warnings: list[str]


def _rects_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    if ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0:
        return False
    inter_w = min(ax1, bx1) - max(ax0, bx0)
    inter_h = min(ay1, by1) - max(ay0, by0)
    inter_area = max(0.0, inter_w) * max(0.0, inter_h)
    a_area = max(1.0, (ax1 - ax0) * (ay1 - ay0))
    return (inter_area / a_area) > 0.35


def _format_table_rows(rows: list[list[str | None]]) -> str:
    formatted_lines: list[str] = []
    for row in rows:
        cells = [" ".join((cell or "").split()) for cell in row]
        non_empty = [c for c in cells if c]
        if non_empty:
            formatted_lines.append(" | ".join(c if c else "-" for c in cells).strip(" |"))
    return "\n".join(formatted_lines)


class PDFExtractionService:
    """Extracts text and tables from PDF pages, falling back to OCR for scanned pages."""

    def __init__(self, ocr_service: ImageOCRService, max_pages: int = 25) -> None:
        self.ocr_service = ocr_service
        self.max_pages = max_pages

    def extract(self, pdf_bytes: bytes, filename: str = "document.pdf") -> PDFExtractionResult:
        try:
            doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        except Exception as exc:
            raise DocumentValidationError(
                f"'{filename}' could not be opened as a valid PDF. It may be corrupted."
            ) from exc

        try:
            if doc.needs_pass:
                raise DocumentValidationError(
                    f"'{filename}' is password-protected. Please upload an unlocked PDF."
                )

            page_count = doc.page_count
            if page_count == 0:
                raise DocumentValidationError(f"'{filename}' has no pages.")
            if page_count > self.max_pages:
                raise DocumentValidationError(
                    f"'{filename}' has {page_count} pages. Please upload a PDF with {self.max_pages} pages or fewer."
                )

            sections: list[ExtractedSection] = []
            doc_warnings: list[str] = []

            for zero_idx in range(page_count):
                page = doc.load_page(zero_idx)
                page_num = zero_idx + 1
                label = f"Page {page_num}"

                # Render lightweight preview image so the user can visually inspect the original page
                preview_pix = page.get_pixmap(dpi=110)
                preview_bytes = preview_pix.tobytes("png")

                text, method, page_warnings, conf = self._extract_single_page(page, label)
                if page_warnings:
                    doc_warnings.extend(page_warnings)

                sections.append(
                    ExtractedSection(
                        index=page_num,
                        label=label,
                        text=text,
                        extraction_method=method,
                        confidence=conf,
                        warnings=page_warnings,
                        preview_bytes=preview_bytes,
                        preview_media_type="image/png",
                    )
                )

            return PDFExtractionResult(
                page_count=page_count,
                sections=sections,
                warnings=doc_warnings,
            )
        finally:
            doc.close()

    def _extract_single_page(
        self, page: pymupdf.Page, label: str
    ) -> tuple[str, ExtractionMethod, list[str], float | None]:
        warnings: list[str] = []

        # 1. Extract tables if present so row/column relationships stay intact
        table_items: list[tuple[tuple[float, float, float, float], str]] = []
        try:
            finder = page.find_tables()
            for tab in finder.tables:
                rows = tab.extract()
                formatted = _format_table_rows(rows)
                if formatted:
                    table_items.append((tuple(tab.bbox), formatted))  # type: ignore[arg-type]
        except Exception:
            table_items = []

        # 2. Extract positioned text blocks and merge with tables in reading order
        raw_blocks = page.get_text("blocks")
        positioned_items: list[tuple[float, float, str]] = []
        for bbox, formatted in table_items:
            positioned_items.append((bbox[1], bbox[0], formatted))

        for blk in raw_blocks:
            # block tuple: (x0, y0, x1, y1, text, block_no, block_type)
            if len(blk) < 7 or blk[6] != 0:
                continue
            bx0, by0, bx1, by1, btext = float(blk[0]), float(blk[1]), float(blk[2]), float(blk[3]), str(blk[4])
            cleaned = "\n".join(line.rstrip() for line in btext.splitlines()).strip()
            if not cleaned:
                continue
            b_rect = (bx0, by0, bx1, by1)
            if any(_rects_overlap(b_rect, t_bbox) for t_bbox, _ in table_items):
                continue
            positioned_items.append((by0, bx0, cleaned))

        positioned_items.sort(key=lambda item: (round(item[0], 1), round(item[1], 1)))
        combined_text = "\n\n".join(item[2] for item in positioned_items if item[2]).strip()

        if len(combined_text) >= 15:
            method: ExtractionMethod = "text+tables" if table_items else "text"
            return combined_text, method, warnings, None

        # 3. Scanned / image-heavy page fallback via OCR
        has_images_or_drawings = bool(page.get_images(full=True)) or bool(page.get_drawings())
        if has_images_or_drawings or not combined_text:
            pix = page.get_pixmap(dpi=200)
            ocr_res = self.ocr_service.extract_text(pix.tobytes("png"), source_label=label)
            if ocr_res.text:
                return ocr_res.text, "ocr", list(ocr_res.warnings), ocr_res.avg_confidence
            if combined_text:
                return combined_text, "text", warnings, None
            warnings.append(f"No readable text was found on {label}.")
            return "", "empty", warnings, None

        return combined_text, "text", warnings, None
