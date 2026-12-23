"""SQLite storage layer for custom pronunciations and session history."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

from backend.models import CustomPronunciationRecord, SessionHistoryRecord


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_term_key(term: str) -> str:
    return term.strip().lower()


class DuplicateTermError(ValueError):
    """Raised when attempting to insert or rename to a duplicate user-defined term."""


class DatabaseManager:
    """Thread-safe SQLite manager for SayItRight persistent state."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS custom_pronunciations (
                    id TEXT PRIMARY KEY,
                    term TEXT NOT NULL,
                    term_key TEXT NOT NULL UNIQUE,
                    spoken_form TEXT NOT NULL,
                    phonetic_hint TEXT NOT NULL DEFAULT '',
                    domain TEXT NOT NULL DEFAULT 'names_places',
                    usage_context TEXT NOT NULL DEFAULT 'user custom pronunciation override',
                    aliases_json TEXT NOT NULL DEFAULT '[]',
                    case_sensitive INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            cp_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(custom_pronunciations)").fetchall()
            }
            if "term_key" not in cp_cols:
                conn.execute("ALTER TABLE custom_pronunciations ADD COLUMN term_key TEXT")
                conn.execute(
                    "UPDATE custom_pronunciations SET term_key = LOWER(TRIM(term)) WHERE term_key IS NULL"
                )
            if "updated_at" not in cp_cols:
                conn.execute("ALTER TABLE custom_pronunciations ADD COLUMN updated_at TEXT")
                conn.execute(
                    "UPDATE custom_pronunciations SET updated_at = created_at WHERE updated_at IS NULL"
                )
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_custom_pronunciations_term_key ON custom_pronunciations(term_key)"
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    input_text TEXT NOT NULL,
                    locale TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    overall_risk REAL NOT NULL,
                    spoken_script TEXT NOT NULL,
                    tts_script TEXT NOT NULL,
                    ssml_script TEXT NOT NULL,
                    critical_entities_json TEXT NOT NULL,
                    raw_session_id TEXT,
                    enhanced_session_id TEXT,
                    raw_stt TEXT,
                    enhanced_stt TEXT,
                    raw_eval_json TEXT,
                    enhanced_eval_json TEXT,
                    retry_triggered INTEGER NOT NULL DEFAULT 0,
                    selected_attempt TEXT NOT NULL DEFAULT 'initial',
                    initial_eval_json TEXT,
                    retry_eval_json TEXT,
                    raw_audio_file TEXT,
                    enhanced_audio_file TEXT,
                    finding_json TEXT
                )
                """
            )
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(runs)").fetchall()
            }
            for col_name, col_def in (
                ("selected_attempt", "TEXT NOT NULL DEFAULT 'initial'"),
                ("initial_eval_json", "TEXT"),
                ("retry_eval_json", "TEXT"),
            ):
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE runs ADD COLUMN {col_name} {col_def}")
            conn.commit()

    @staticmethod
    def _row_to_pronunciation(row: sqlite3.Row) -> CustomPronunciationRecord:
        return CustomPronunciationRecord(
            id=row["id"],
            term=row["term"],
            term_key=row["term_key"] or normalize_term_key(row["term"]),
            spoken_form=row["spoken_form"],
            phonetic_hint=row["phonetic_hint"],
            domain=row["domain"],
            usage_context=row["usage_context"],
            aliases=json.loads(row["aliases_json"]),
            case_sensitive=bool(row["case_sensitive"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"] or row["created_at"],
        )

    def create_custom_pronunciation(
        self,
        entry_id: str,
        term: str,
        spoken_form: str,
        phonetic_hint: str,
        domain: str,
        usage_context: str,
        aliases: list[str],
        case_sensitive: bool,
    ) -> CustomPronunciationRecord:
        now = _utc_now_iso()
        term_key = normalize_term_key(term)
        with self._lock, self._connect() as conn:
            dup = conn.execute(
                "SELECT id FROM custom_pronunciations WHERE term_key = ? OR id = ?",
                (term_key, entry_id),
            ).fetchone()
            if dup is not None:
                raise DuplicateTermError(
                    f"Custom pronunciation for '{term}' already exists."
                )
            conn.execute(
                """
                INSERT INTO custom_pronunciations (
                    id, term, term_key, spoken_form, phonetic_hint, domain,
                    usage_context, aliases_json, case_sensitive, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry_id,
                    term,
                    term_key,
                    spoken_form,
                    phonetic_hint,
                    domain,
                    usage_context,
                    json.dumps(aliases),
                    int(case_sensitive),
                    now,
                    now,
                ),
            )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM custom_pronunciations WHERE id = ?",
                (entry_id,),
            ).fetchone()
        assert row is not None
        return self._row_to_pronunciation(row)

    def update_custom_pronunciation(
        self,
        entry_id: str,
        new_id: str,
        term: str,
        spoken_form: str,
        phonetic_hint: str,
        domain: str,
        usage_context: str,
        aliases: list[str],
        case_sensitive: bool,
    ) -> CustomPronunciationRecord | None:
        now = _utc_now_iso()
        term_key = normalize_term_key(term)
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM custom_pronunciations WHERE id = ?",
                (entry_id,),
            ).fetchone()
            if existing is None:
                return None

            conflict = conn.execute(
                "SELECT id FROM custom_pronunciations WHERE (term_key = ? OR id = ?) AND id != ?",
                (term_key, new_id, entry_id),
            ).fetchone()
            if conflict is not None:
                raise DuplicateTermError(
                    f"Custom pronunciation for '{term}' already exists."
                )

            conn.execute(
                """
                UPDATE custom_pronunciations
                SET id = ?, term = ?, term_key = ?, spoken_form = ?, phonetic_hint = ?,
                    domain = ?, usage_context = ?, aliases_json = ?, case_sensitive = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    new_id,
                    term,
                    term_key,
                    spoken_form,
                    phonetic_hint,
                    domain,
                    usage_context,
                    json.dumps(aliases),
                    int(case_sensitive),
                    now,
                    entry_id,
                ),
            )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM custom_pronunciations WHERE id = ?",
                (new_id,),
            ).fetchone()
        assert row is not None
        return self._row_to_pronunciation(row)

    def get_custom_pronunciation(self, entry_id: str) -> CustomPronunciationRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM custom_pronunciations WHERE id = ?",
                (entry_id,),
            ).fetchone()
        return self._row_to_pronunciation(row) if row is not None else None

    def list_custom_pronunciations(self) -> list[CustomPronunciationRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM custom_pronunciations ORDER BY created_at DESC"
            ).fetchall()
        return [self._row_to_pronunciation(row) for row in rows]

    def delete_custom_pronunciation(self, entry_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM custom_pronunciations WHERE id = ?", (entry_id,))
            conn.commit()
            return cur.rowcount > 0

    def save_run(self, record: dict[str, Any] | SessionHistoryRecord) -> SessionHistoryRecord:
        data = (
            {
                "id": record.id,
                "created_at": record.created_at or _utc_now_iso(),
                "mode": record.mode,
                "input_text": record.input_text,
                "locale": record.locale,
                "domain": record.domain,
                "confidence": record.confidence,
                "overall_risk": record.overall_risk,
                "spoken_script": record.spoken_script,
                "tts_script": record.tts_script,
                "ssml_script": record.ssml_script,
                "critical_entities": record.critical_entities,
                "raw_session_id": record.raw_session_id,
                "enhanced_session_id": record.enhanced_session_id,
                "raw_stt": record.raw_stt,
                "enhanced_stt": record.enhanced_stt,
                "raw_eval": record.raw_eval,
                "enhanced_eval": record.enhanced_eval,
                "retry_triggered": record.retry_triggered,
                "selected_attempt": record.selected_attempt,
                "initial_eval": record.initial_eval,
                "retry_eval": record.retry_eval,
                "raw_audio_file": record.raw_audio_file,
                "enhanced_audio_file": record.enhanced_audio_file,
                "finding": record.finding,
            }
            if isinstance(record, SessionHistoryRecord)
            else record
        )
        created_at = data.get("created_at") or _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    id, created_at, mode, input_text, locale, domain, confidence,
                    overall_risk, spoken_script, tts_script, ssml_script,
                    critical_entities_json, raw_session_id, enhanced_session_id,
                    raw_stt, enhanced_stt, raw_eval_json, enhanced_eval_json,
                    retry_triggered, selected_attempt, initial_eval_json, retry_eval_json,
                    raw_audio_file, enhanced_audio_file, finding_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    data["id"],
                    created_at,
                    data["mode"],
                    data["input_text"],
                    data["locale"],
                    data["domain"],
                    float(data["confidence"]),
                    float(data["overall_risk"]),
                    data["spoken_script"],
                    data["tts_script"],
                    data["ssml_script"],
                    json.dumps(data.get("critical_entities", [])),
                    data.get("raw_session_id"),
                    data.get("enhanced_session_id"),
                    data.get("raw_stt"),
                    data.get("enhanced_stt"),
                    json.dumps(data["raw_eval"]) if data.get("raw_eval") is not None else None,
                    json.dumps(data["enhanced_eval"]) if data.get("enhanced_eval") is not None else None,
                    int(bool(data.get("retry_triggered", False))),
                    data.get("selected_attempt", "initial"),
                    json.dumps(data["initial_eval"]) if data.get("initial_eval") is not None else None,
                    json.dumps(data["retry_eval"]) if data.get("retry_eval") is not None else None,
                    data.get("raw_audio_file"),
                    data.get("enhanced_audio_file"),
                    json.dumps(data["finding"]) if data.get("finding") is not None else None,
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (data["id"],)).fetchone()
        assert row is not None
        return self._row_to_run(row)

    def list_runs(self, limit: int = 25, mode: str | None = None) -> list[SessionHistoryRecord]:
        with self._lock, self._connect() as conn:
            if mode:
                rows = conn.execute(
                    "SELECT * FROM runs WHERE mode = ? ORDER BY created_at DESC LIMIT ?",
                    (mode, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_run(row) for row in rows]

    def get_run(self, run_id: str) -> SessionHistoryRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return self._row_to_run(row) if row is not None else None

    def delete_run(self, run_id: str) -> SessionHistoryRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                return None
            conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))
            conn.commit()
        return self._row_to_run(row)

    @staticmethod
    def _row_to_run(row: sqlite3.Row) -> SessionHistoryRecord:
        return SessionHistoryRecord(
            id=row["id"],
            created_at=row["created_at"],
            mode=row["mode"],
            input_text=row["input_text"],
            locale=row["locale"],
            domain=row["domain"],
            confidence=row["confidence"],
            overall_risk=row["overall_risk"],
            spoken_script=row["spoken_script"],
            tts_script=row["tts_script"],
            ssml_script=row["ssml_script"],
            critical_entities=json.loads(row["critical_entities_json"]),
            raw_session_id=row["raw_session_id"],
            enhanced_session_id=row["enhanced_session_id"],
            raw_stt=row["raw_stt"],
            enhanced_stt=row["enhanced_stt"],
            raw_eval=json.loads(row["raw_eval_json"]) if row["raw_eval_json"] else None,
            enhanced_eval=json.loads(row["enhanced_eval_json"]) if row["enhanced_eval_json"] else None,
            retry_triggered=bool(row["retry_triggered"]),
            selected_attempt=row["selected_attempt"] if "selected_attempt" in row.keys() else "initial",
            initial_eval=json.loads(row["initial_eval_json"]) if ("initial_eval_json" in row.keys() and row["initial_eval_json"]) else None,
            retry_eval=json.loads(row["retry_eval_json"]) if ("retry_eval_json" in row.keys() and row["retry_eval_json"]) else None,
            raw_audio_file=row["raw_audio_file"],
            enhanced_audio_file=row["enhanced_audio_file"],
            finding=json.loads(row["finding_json"]) if row["finding_json"] else None,
        )
