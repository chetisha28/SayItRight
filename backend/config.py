"""Server configuration and environment loading for SayItRight FastAPI backend."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent


def _parse_cors_origins(raw: str | None) -> list[str]:
    if raw:
        return [origin.strip() for origin in raw.split(",") if origin.strip()]
    return [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables (never exposed to clients)."""

    repo_root: Path = REPO_ROOT
    env_path: Path = field(default_factory=lambda: REPO_ROOT / ".env")
    data_dir: Path = field(default_factory=lambda: REPO_ROOT / "data")
    artifacts_dir: Path = field(default_factory=lambda: REPO_ROOT / "artifacts")
    db_path: Path = field(default_factory=lambda: REPO_ROOT / "artifacts" / "sayitright.db")
    custom_glossary_path: Path = field(
        default_factory=lambda: REPO_ROOT / "artifacts" / "custom_pronunciations.json"
    )
    audio_dir: Path = field(default_factory=lambda: REPO_ROOT / "artifacts" / "audio_runs")
    temp_docs_dir: Path = field(default_factory=lambda: REPO_ROOT / "artifacts" / "temp_documents")
    default_locale: str = "en-IN"
    max_text_length: int = 10000
    max_upload_bytes: int = 15 * 1024 * 1024
    max_pdf_pages: int = 25
    max_images_per_upload: int = 10
    document_retention_seconds: int = 1800
    cors_origins: list[str] = field(
        default_factory=lambda: _parse_cors_origins(os.getenv("SAYITRIGHT_CORS_ORIGINS"))
    )

    def __post_init__(self) -> None:
        if self.env_path.exists():
            load_dotenv(self.env_path, override=False)

    def resolve_gradium_api_key(self) -> str:
        """Read Gradium API key from environment (supporting GRADIUM_API_KEY and GRADIUM_API)."""
        if self.env_path.exists():
            load_dotenv(self.env_path, override=False)
        return (os.getenv("GRADIUM_API_KEY") or os.getenv("GRADIUM_API") or "").strip()

    @property
    def gradium_configured(self) -> bool:
        return bool(self.resolve_gradium_api_key())
