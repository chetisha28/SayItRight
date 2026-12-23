"""Word (.docx) extraction service preserving headings, paragraphs, and tables."""

from __future__ import annotations

import io

from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from backend.services.documents.pdf_service import ExtractedSection
from backend.services.documents.validator import DocumentValidationError


def _format_docx_table(table: Table) -> str:
    lines: list[str] = []
    for row in table.rows:
        cells = [" ".join(cell.text.split()) for cell in row.cells]
        if any(cells):
            lines.append(" | ".join(c if c else "-" for c in cells))
    return "\n".join(lines)


class DOCXExtractionService:
    """Extracts paragraphs, headings, and tables from .docx files in reading order."""

    def extract(self, docx_bytes: bytes, filename: str = "document.docx") -> list[ExtractedSection]:
        try:
            doc = Document(io.BytesIO(docx_bytes))
        except Exception as exc:
            raise DocumentValidationError(
                f"'{filename}' could not be opened as a Word document."
            ) from exc

        blocks: list[tuple[bool, str]] = []
        body = doc.element.body
        for child in body:
            if isinstance(child, CT_P):
                para = Paragraph(child, doc)
                text = " ".join(para.text.split()).strip()
                if not text:
                    continue
                style_name = (para.style.name or "").lower() if para.style else ""
                is_heading = style_name.startswith("heading") or style_name == "title"
                blocks.append((is_heading, text))
            elif isinstance(child, CT_Tbl):
                tbl = Table(child, doc)
                table_text = _format_docx_table(tbl)
                if table_text:
                    blocks.append((False, table_text))

        if not blocks:
            return []

        # Group cleanly by Heading blocks when the document has multiple headings
        heading_count = sum(1 for is_h, _ in blocks if is_h)
        if heading_count >= 2:
            sections: list[ExtractedSection] = []
            current_label = "Section 1"
            current_lines: list[str] = []

            for is_h, text in blocks:
                if is_h and current_lines:
                    idx = len(sections) + 1
                    sections.append(
                        ExtractedSection(
                            index=idx,
                            label=current_label,
                            text="\n\n".join(current_lines).strip(),
                            extraction_method="docx",
                        )
                    )
                    current_lines = [text]
                    current_label = f"Section {idx + 1}: {text[:40]}"
                else:
                    if is_h and not current_lines:
                        current_label = f"Section {len(sections) + 1}: {text[:40]}"
                    current_lines.append(text)

            if current_lines:
                idx = len(sections) + 1
                sections.append(
                    ExtractedSection(
                        index=idx,
                        label=current_label,
                        text="\n\n".join(current_lines).strip(),
                        extraction_method="docx",
                    )
                )
            return sections

        full_text = "\n\n".join(text for _, text in blocks).strip()
        return [
            ExtractedSection(
                index=1,
                label="Section 1",
                text=full_text,
                extraction_method="docx",
            )
        ]
