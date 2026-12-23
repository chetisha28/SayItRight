"""Image OCR service using RapidOCR (ONNX Runtime) with reading-order reconstruction."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from statistics import median
from threading import Lock
from typing import Any

import numpy as np
from PIL import Image, ImageOps


@dataclass(frozen=True)
class OCRLine:
    """Single recognized text span with bounding coordinates and confidence."""

    text: str
    confidence: float
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @property
    def y_center(self) -> float:
        return (self.y_min + self.y_max) / 2.0

    @property
    def height(self) -> float:
        return max(1.0, self.y_max - self.y_min)


@dataclass(frozen=True)
class OCRResult:
    """Structured OCR output with quality confidence and warnings."""

    text: str
    avg_confidence: float | None
    low_confidence_count: int
    line_count: int
    warnings: list[str] = field(default_factory=list)


def reconstruct_reading_order(lines: list[OCRLine]) -> str:
    """Sort OCR bounding boxes into natural top-to-bottom, left-to-right reading order."""
    if not lines:
        return ""

    med_h = median(line.height for line in lines)
    row_threshold = max(8.0, med_h * 0.65)

    sorted_y = sorted(lines, key=lambda ln: (ln.y_center, ln.x_min))
    rows: list[list[OCRLine]] = []

    for item in sorted_y:
        if not rows:
            rows.append([item])
            continue
        prev_row = rows[-1]
        prev_center = sum(r.y_center for r in prev_row) / len(prev_row)
        if abs(item.y_center - prev_center) <= row_threshold:
            prev_row.append(item)
        else:
            rows.append([item])

    output_lines: list[str] = []
    prev_row_bottom: float | None = None
    paragraph_gap = max(14.0, med_h * 1.4)

    for row in rows:
        row.sort(key=lambda ln: ln.x_min)
        row_top = min(ln.y_min for ln in row)
        row_bottom = max(ln.y_max for ln in row)
        joined = " ".join(ln.text.strip() for ln in row if ln.text.strip()).strip()
        if not joined:
            continue
        if prev_row_bottom is not None and (row_top - prev_row_bottom) > paragraph_gap:
            output_lines.append("")
        output_lines.append(joined)
        prev_row_bottom = row_bottom

    return "\n".join(output_lines).strip()


class ImageOCRService:
    """Extracts text from photos, screenshots, and scanned pages preserving reading order."""

    def __init__(self) -> None:
        self._engine: Any = None
        self._lock = Lock()

    def _get_engine(self) -> Any:
        with self._lock:
            if self._engine is None:
                from rapidocr_onnxruntime import RapidOCR

                self._engine = RapidOCR()
            return self._engine

    @staticmethod
    def _prepare_image_array(image_bytes: bytes) -> np.ndarray:
        with Image.open(io.BytesIO(image_bytes)) as raw_img:
            img = ImageOps.exif_transpose(raw_img)
            if img.mode in {"RGBA", "LA", "P"}:
                rgba = img.convert("RGBA")
                white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                img = Image.alpha_composite(white_bg, rgba).convert("RGB")
            elif img.mode != "RGB":
                img = img.convert("RGB")

            # Gently upscale small screenshots/clips so tiny digits & dosages remain crisp
            w, h = img.size
            if min(w, h) < 420 and max(w, h) < 1400:
                scale = min(2.0, 900.0 / max(1, max(w, h)))
                if scale > 1.15:
                    img = img.resize(
                        (int(round(w * scale)), int(round(h * scale))),
                        Image.Resampling.LANCZOS,
                    )

            return np.asarray(img)

    def extract_text(self, image_bytes: bytes, source_label: str = "image") -> OCRResult:
        arr = self._prepare_image_array(image_bytes)
        engine = self._get_engine()
        with self._lock:
            raw_results, _ = engine(arr)

        if not raw_results:
            return OCRResult(
                text="",
                avg_confidence=None,
                low_confidence_count=0,
                line_count=0,
                warnings=[
                    f"No readable text was found in {source_label}. Try a clearer photo or check the image."
                ],
            )

        parsed: list[OCRLine] = []
        for entry in raw_results:
            if not entry or len(entry) < 3:
                continue
            box, raw_text, raw_conf = entry[0], entry[1], entry[2]
            text = str(raw_text).strip()
            if not text:
                continue
            conf = float(raw_conf)
            xs = [float(pt[0]) for pt in box]
            ys = [float(pt[1]) for pt in box]
            parsed.append(
                OCRLine(
                    text=text,
                    confidence=conf,
                    x_min=min(xs),
                    y_min=min(ys),
                    x_max=max(xs),
                    y_max=max(ys),
                )
            )

        if not parsed:
            return OCRResult(
                text="",
                avg_confidence=None,
                low_confidence_count=0,
                line_count=0,
                warnings=[
                    f"No readable text was found in {source_label}."
                ],
            )

        ordered_text = reconstruct_reading_order(parsed)
        avg_conf = sum(ln.confidence for ln in parsed) / len(parsed)
        low_conf_count = sum(1 for ln in parsed if ln.confidence < 0.72)

        warnings: list[str] = []
        if avg_conf < 0.78 or low_conf_count > 0:
            warnings.append(
                f"Some words in {source_label} looked blurry or faint. Please double-check numbers, dates, and names before continuing."
            )

        return OCRResult(
            text=ordered_text,
            avg_confidence=round(avg_conf, 3),
            low_confidence_count=low_conf_count,
            line_count=len(parsed),
            warnings=warnings,
        )
