"""Plain text (.txt) extraction service preserving formatting, numbers, and symbols."""

from __future__ import annotations

from backend.services.documents.pdf_service import ExtractedSection
from backend.services.documents.validator import DocumentValidationError

SECTION_TARGET_CHARS = 3500


class TXTExtractionService:
    """Safely decodes plain text files into clean section chunks without dropping characters."""

    @staticmethod
    def _decode_bytes(raw: bytes, filename: str) -> str:
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                return raw.decode(encoding)
            except UnicodeDecodeError:
                continue
        raise DocumentValidationError(
            f"'{filename}' could not be decoded as readable text."
        )

    def extract(self, txt_bytes: bytes, filename: str = "notes.txt") -> list[ExtractedSection]:
        decoded = self._decode_bytes(txt_bytes, filename).replace("\r\n", "\n").replace("\r", "\n")
        cleaned = decoded.strip()
        if not cleaned:
            return []

        if len(cleaned) <= SECTION_TARGET_CHARS:
            return [
                ExtractedSection(
                    index=1,
                    label="Section 1",
                    text=cleaned,
                    extraction_method="text",
                )
            ]

        paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
        sections: list[ExtractedSection] = []
        buf: list[str] = []
        buf_len = 0

        for para in paragraphs:
            if buf and (buf_len + len(para) + 2) > SECTION_TARGET_CHARS:
                idx = len(sections) + 1
                sections.append(
                    ExtractedSection(
                        index=idx,
                        label=f"Part {idx}",
                        text="\n\n".join(buf),
                        extraction_method="text",
                    )
                )
                buf = [para]
                buf_len = len(para)
            else:
                buf.append(para)
                buf_len += len(para) + 2

        if buf:
            idx = len(sections) + 1
            sections.append(
                ExtractedSection(
                    index=idx,
                    label=f"Part {idx}",
                    text="\n\n".join(buf),
                    extraction_method="text",
                )
            )

        return sections
