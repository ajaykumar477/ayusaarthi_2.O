"""PostgreSQL-backed registry for Drive files and their indexed chunks."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from backend.app.core.config import get_settings
from backend.app.core.db import get_pool

logger = logging.getLogger(__name__)
settings = get_settings()

STATUS_PENDING = "pending"
STATUS_PROCESSING = "processing"
STATUS_INDEXED = "indexed"
STATUS_FAILED = "failed"
STATUS_NEEDS_UPDATE = "needs_update"
STATUS_MISSING = "missing"
STATUS_IGNORED = "ignored"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def init_ingestion_db() -> None:
    """Create the PostgreSQL ingestion tables and indexes if absent."""
    statements = [
        """
        CREATE TABLE IF NOT EXISTS ingestion_files (
            drive_file_id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            mime_type TEXT NOT NULL DEFAULT '',
            folder_path TEXT NOT NULL DEFAULT '',
            modified_time TEXT NOT NULL DEFAULT '',
            source_checksum TEXT NOT NULL DEFAULT '',
            content_hash TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'pending',
            expected_chunk_count INTEGER NOT NULL DEFAULT 0,
            indexed_chunk_count INTEGER NOT NULL DEFAULT 0,
            embedding_model TEXT NOT NULL DEFAULT '',
            web_view_link TEXT NOT NULL DEFAULT '',
            last_attempt_at TIMESTAMPTZ,
            last_success_at TIMESTAMPTZ,
            last_error TEXT NOT NULL DEFAULT '',
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS ingestion_chunks (
            id BIGSERIAL PRIMARY KEY,
            drive_file_id TEXT NOT NULL REFERENCES ingestion_files(drive_file_id) ON DELETE CASCADE,
            content_hash TEXT NOT NULL DEFAULT '',
            chunk_index INTEGER NOT NULL,
            chunk_hash TEXT NOT NULL DEFAULT '',
            point_id TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'pending',
            retry_count INTEGER NOT NULL DEFAULT 0,
            last_error TEXT NOT NULL DEFAULT '',
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT uq_ingestion_chunk_file_version_index
                UNIQUE (drive_file_id, content_hash, chunk_index)
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_chunks_file ON ingestion_chunks(drive_file_id)",
        "CREATE INDEX IF NOT EXISTS idx_ingestion_files_status ON ingestion_files(status)",
    ]
    with get_pool().connection() as con:
        for statement in statements:
            con.execute(statement)
    logger.info("PostgreSQL ingestion registry initialized")


def get_file_record(drive_file_id: str) -> Optional[dict]:
    with get_pool().connection() as con:
        row = con.execute(
            "SELECT * FROM ingestion_files WHERE drive_file_id = %s", (drive_file_id,)
        ).fetchone()
        return dict(row) if row else None


def get_all_file_records() -> list[dict]:
    with get_pool().connection() as con:
        rows = con.execute("SELECT * FROM ingestion_files ORDER BY updated_at DESC").fetchall()
        return [dict(row) for row in rows]


def upsert_file_record(
    drive_file_id: str,
    filename: str,
    mime_type: str = "",
    folder_path: str = "",
    modified_time: str = "",
    source_checksum: str = "",
    content_hash: str = "",
    status: str = STATUS_PENDING,
    expected_chunk_count: int = 0,
    indexed_chunk_count: int = 0,
    embedding_model: str = "",
    web_view_link: str = "",
    last_error: str = "",
) -> None:
    now = _now()
    with get_pool().connection() as con:
        con.execute(
            """
            INSERT INTO ingestion_files (
                drive_file_id, filename, mime_type, folder_path, modified_time,
                source_checksum, content_hash, status, expected_chunk_count,
                indexed_chunk_count, embedding_model, web_view_link,
                last_attempt_at, last_error, updated_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (drive_file_id) DO UPDATE SET
                filename = EXCLUDED.filename,
                mime_type = EXCLUDED.mime_type,
                folder_path = EXCLUDED.folder_path,
                modified_time = EXCLUDED.modified_time,
                source_checksum = EXCLUDED.source_checksum,
                content_hash = EXCLUDED.content_hash,
                status = EXCLUDED.status,
                expected_chunk_count = EXCLUDED.expected_chunk_count,
                indexed_chunk_count = EXCLUDED.indexed_chunk_count,
                embedding_model = EXCLUDED.embedding_model,
                web_view_link = EXCLUDED.web_view_link,
                last_attempt_at = EXCLUDED.last_attempt_at,
                last_error = EXCLUDED.last_error,
                updated_at = EXCLUDED.updated_at
            """,
            (
                drive_file_id, filename, mime_type, folder_path, modified_time,
                source_checksum, content_hash, status, expected_chunk_count,
                indexed_chunk_count, embedding_model, web_view_link,
                now, last_error, now,
            ),
        )


def update_file_status(
    drive_file_id: str,
    status: str,
    *,
    indexed_chunk_count: int | None = None,
    content_hash: str | None = None,
    expected_chunk_count: int | None = None,
    last_error: str = "",
    last_success: bool = False,
) -> None:
    now = _now()
    updates = ["status = %s", "last_attempt_at = %s", "last_error = %s", "updated_at = %s"]
    params: list = [status, now, last_error, now]
    if indexed_chunk_count is not None:
        updates.append("indexed_chunk_count = %s")
        params.append(indexed_chunk_count)
    if content_hash is not None:
        updates.append("content_hash = %s")
        params.append(content_hash)
    if expected_chunk_count is not None:
        updates.append("expected_chunk_count = %s")
        params.append(expected_chunk_count)
    if last_success:
        updates.append("last_success_at = %s")
        params.append(now)
    params.append(drive_file_id)
    with get_pool().connection() as con:
        con.execute(
            f"UPDATE ingestion_files SET {', '.join(updates)} WHERE drive_file_id = %s",
            params,
        )


def get_all_tracked_file_ids() -> set[str]:
    with get_pool().connection() as con:
        rows = con.execute("SELECT drive_file_id FROM ingestion_files").fetchall()
        return {row["drive_file_id"] for row in rows}


def mark_files_missing(file_ids: set[str]) -> None:
    if not file_ids:
        return
    now = _now()
    with get_pool().connection() as con:
        con.cursor().executemany(
            "UPDATE ingestion_files SET status = %s, updated_at = %s WHERE drive_file_id = %s",
            [(STATUS_MISSING, now, file_id) for file_id in file_ids],
        )


def upsert_chunk_record(
    drive_file_id: str,
    content_hash: str,
    chunk_index: int,
    chunk_hash: str,
    point_id: str,
    status: str = STATUS_PENDING,
    last_error: str = "",
) -> None:
    with get_pool().connection() as con:
        con.execute(
            """
            INSERT INTO ingestion_chunks (
                drive_file_id, content_hash, chunk_index, chunk_hash, point_id, status, last_error
            ) VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (drive_file_id, content_hash, chunk_index) DO UPDATE SET
                chunk_hash = EXCLUDED.chunk_hash,
                point_id = EXCLUDED.point_id,
                status = EXCLUDED.status,
                last_error = EXCLUDED.last_error
            """,
            (drive_file_id, content_hash, chunk_index, chunk_hash, point_id, status, last_error),
        )


def get_chunk_records(drive_file_id: str, content_hash: str = "") -> list[dict]:
    with get_pool().connection() as con:
        if content_hash:
            rows = con.execute(
                """SELECT * FROM ingestion_chunks
                   WHERE drive_file_id = %s AND content_hash = %s ORDER BY chunk_index""",
                (drive_file_id, content_hash),
            ).fetchall()
        else:
            rows = con.execute(
                "SELECT * FROM ingestion_chunks WHERE drive_file_id = %s ORDER BY chunk_index",
                (drive_file_id,),
            ).fetchall()
        return [dict(row) for row in rows]


def delete_chunk_records(drive_file_id: str, content_hash: str = "") -> None:
    with get_pool().connection() as con:
        if content_hash:
            con.execute(
                "DELETE FROM ingestion_chunks WHERE drive_file_id = %s AND content_hash = %s",
                (drive_file_id, content_hash),
            )
        else:
            con.execute("DELETE FROM ingestion_chunks WHERE drive_file_id = %s", (drive_file_id,))


def get_indexed_chunk_count(drive_file_id: str, content_hash: str) -> int:
    with get_pool().connection() as con:
        row = con.execute(
            """SELECT COUNT(*) AS cnt FROM ingestion_chunks
               WHERE drive_file_id = %s AND content_hash = %s AND status = %s""",
            (drive_file_id, content_hash, STATUS_INDEXED),
        ).fetchone()
        return int(row["cnt"]) if row else 0


def get_ingestion_summary() -> dict:
    with get_pool().connection() as con:
        total = con.execute("SELECT COUNT(*) AS cnt FROM ingestion_files").fetchone()["cnt"]
        by_status = {
            row["status"]: row["cnt"]
            for row in con.execute(
                "SELECT status, COUNT(*) AS cnt FROM ingestion_files GROUP BY status"
            ).fetchall()
        }
        total_chunks = con.execute("SELECT COUNT(*) AS cnt FROM ingestion_chunks").fetchone()["cnt"]
        indexed_chunks = con.execute(
            "SELECT COUNT(*) AS cnt FROM ingestion_chunks WHERE status = %s", (STATUS_INDEXED,)
        ).fetchone()["cnt"]
        return {
            "total_files": int(total),
            "by_status": {key: int(value) for key, value in by_status.items()},
            "total_chunks": int(total_chunks),
            "indexed_chunks": int(indexed_chunks),
        }
