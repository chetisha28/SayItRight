"""Uploaded file validation service (extensions, magic headers, size, safety checks)."""

from __future__ import annotations

import io
import os
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image, UnidentifiedImageError

DocumentKind = Literal["pdf", "image", "docx", "txt"]

ALLOWED_EXTENSIONS: dict[str, DocumentKind] = {
    ".pdf": "pdf",
    ".jpg": "image",
    ".jpeg": "image",
    ".png": "image",
    ".webp": "image",
    ".docx": "docx",
    ".txt": "txt",
}

IMAGE_FORMATS_BY_EXT: dict[str, set[str]] = {
    ".jpg": {"JPEG"},
    ".jpeg": {"JPEG"},
    ".png": {"PNG"},
    ".webp": {"WEBP"},
}

MAX_IMAGE_PIXELS = 40_000_000


class DocumentValidationError(ValueError):
    """Raised when an uploaded document fails extension, content, or size validation."""


@dataclass(frozen=True)
class ValidatedUpload:
    """Validated file payload safe to pass to format-specific extractors."""

    filename: str
    extension: str
    kind: DocumentKind
    content: bytes
    size_bytes: int


def sanitize_filename(raw_name: str | None) -> str:
    """Return a safe display basename with directory components and control chars removed."""
    base = os.path.basename((raw_name or "uploaded_file").replace("\\", "/")).strip()
    cleaned = re.sub(r"[^A-Za-z0-9._ -]+", "_", base).strip(". ")
    return cleaned[:120] or "uploaded_file"


class DocumentValidator:
    """Validates uploaded files for type integrity, size limits, and safety."""

    def __init__(
        self,
        max_upload_bytes: int = 15 * 1024 * 1024,
        max_images_per_upload: int = 10,
    ) -> None:
        self.max_upload_bytes = max_upload_bytes
        self.max_images_per_upload = max_images_per_upload

    def validate_batch(
        self,
        files: list[tuple[str | None, bytes]],
    ) -> list[ValidatedUpload]:
        if not files:
            raise DocumentValidationError("Please choose at least one file to upload.")

        validated: list[ValidatedUpload] = []
        total_bytes = 0
        for raw_name, content in files:
            item = self.validate_single(raw_name, content)
            total_bytes += item.size_bytes
            validated.append(item)

        kinds = {item.kind for item in validated}
        if len(kinds) > 1:
            raise DocumentValidationError(
                "Please upload one type of file at a time (either PDF, images, Word, or text)."
            )

        only_kind = next(iter(kinds))
        if only_kind != "image" and len(validated) > 1:
            raise DocumentValidationError(
                "Please upload one document at a time. Multiple uploads are supported for images."
            )

        if only_kind == "image" and len(validated) > self.max_images_per_upload:
            raise DocumentValidationError(
                f"You can upload up to {self.max_images_per_upload} images at once."
            )

        if total_bytes > self.max_upload_bytes * (2 if only_kind == "image" else 1):
            limit_mb = self.max_upload_bytes // (1024 * 1024)
            raise DocumentValidationError(
                f"Total upload size is too large. Please keep files under {limit_mb} MB."
            )

        return validated

    def validate_single(self, raw_name: str | None, content: bytes) -> ValidatedUpload:
        safe_name = sanitize_filename(raw_name)
        ext = Path(safe_name).suffix.lower()
        kind = ALLOWED_EXTENSIONS.get(ext)
        if kind is None:
            raise DocumentValidationError(
                f"'{safe_name}' isn't a supported file type. Supported files: PDF, JPG, PNG, WEBP, DOCX, or TXT."
            )

        size_bytes = len(content)
        if size_bytes == 0:
            raise DocumentValidationError(f"'{safe_name}' is empty.")

        if size_bytes > self.max_upload_bytes:
            limit_mb = self.max_upload_bytes // (1024 * 1024)
            raise DocumentValidationError(
                f"'{safe_name}' is too large ({size_bytes / (1024 * 1024):.1f} MB). Maximum size is {limit_mb} MB."
            )

        if kind == "pdf":
            self._validate_pdf_bytes(safe_name, content)
        elif kind == "image":
            self._validate_image_bytes(safe_name, ext, content)
        elif kind == "docx":
            self._validate_docx_bytes(safe_name, content)
        elif kind == "txt":
            self._validate_txt_bytes(safe_name, content)

        return ValidatedUpload(
            filename=safe_name,
            extension=ext,
            kind=kind,
            content=content,
            size_bytes=size_bytes,
        )

    @staticmethod
    def _validate_pdf_bytes(filename: str, content: bytes) -> None:
        header = content[:1024].lstrip()
        if not header.startswith(b"%PDF-"):
            raise DocumentValidationError(
                f"'{filename}' doesn't appear to be a valid PDF file."
            )

    @staticmethod
    def _validate_image_bytes(filename: str, ext: str, content: bytes) -> None:
        try:
            old_limit = Image.MAX_IMAGE_PIXELS
            Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
            try:
                with Image.open(io.BytesIO(content)) as img:
                    img.verify()
                    fmt = (img.format or "").upper()
            finally:
                Image.MAX_IMAGE_PIXELS = old_limit
        except Image.DecompressionBombError as exc:
            raise DocumentValidationError(
                f"'{filename}' has dimensions that are too large to process safely."
            ) from exc
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise DocumentValidationError(
                f"'{filename}' couldn't be opened as an image. It may be corrupted."
            ) from exc

        expected_formats = IMAGE_FORMATS_BY_EXT.get(ext, set())
        if expected_formats and fmt not in expected_formats:
            raise DocumentValidationError(
                f"'{filename}' content ({fmt or 'unknown'}) doesn't match its {ext} extension."
            )

    @staticmethod
    def _validate_docx_bytes(filename: str, content: bytes) -> None:
        if not content.startswith(b"PK"):
            raise DocumentValidationError(
                f"'{filename}' doesn't appear to be a valid Word (.docx) file."
            )
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                names = set(zf.namelist())
                if "word/document.xml" not in names:
                    raise DocumentValidationError(
                        f"'{filename}' is missing Word document content."
                    )
                total_uncompressed = sum(info.file_size for info in zf.infolist())
                if total_uncompressed > 50 * 1024 * 1024:
                    raise DocumentValidationError(
                        f"'{filename}' expands beyond the safe size limit."
                    )
        except DocumentValidationError:
            raise
        except (zipfile.BadZipFile, OSError) as exc:
            raise DocumentValidationError(
                f"'{filename}' couldn't be opened as a Word document. It may be corrupted."
            ) from exc

    @staticmethod
    def _validate_txt_bytes(filename: str, content: bytes) -> None:
        if b"\x00" in content[:4096]:
            raise DocumentValidationError(
                f"'{filename}' looks like a binary file rather than plain text."
            )
