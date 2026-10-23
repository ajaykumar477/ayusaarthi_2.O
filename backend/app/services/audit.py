"""PostgreSQL-backed chat audit trail."""
import json
from datetime import datetime, timezone
from typing import Iterable

from backend.app.core.db import get_pool


def init_db() -> None:
    with get_pool().connection() as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS query_audit (
                id BIGSERIAL PRIMARY KEY,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                question TEXT NOT NULL,
                source_used TEXT NOT NULL,
                trace_json TEXT NOT NULL
            )
            """
        )
        con.execute("CREATE INDEX IF NOT EXISTS idx_query_audit_created_at ON query_audit(created_at DESC)")


def write_audit(question: str, source_used: str, trace: list[str]) -> None:
    with get_pool().connection() as con:
        con.execute(
            "INSERT INTO query_audit(created_at, question, source_used, trace_json) VALUES (%s, %s, %s, %s)",
            (datetime.now(timezone.utc), question, source_used, json.dumps(trace, ensure_ascii=False)),
        )


def import_legacy_audit_rows(rows: Iterable[dict]) -> int:
    """Import SQLite audit records while preserving legacy IDs; existing IDs are skipped."""
    records = list(rows)
    if not records:
        return 0
    with get_pool().connection() as con:
        for row in records:
            con.execute(
                """INSERT INTO query_audit(id, created_at, question, source_used, trace_json)
                   VALUES (%s, %s, %s, %s, %s) ON CONFLICT (id) DO NOTHING""",
                (
                    row.get("id"), row.get("created_at") or datetime.now(timezone.utc),
                    row.get("question") or "", row.get("source_used") or "unknown",
                    row.get("trace_json") or "[]",
                ),
            )
        con.execute(
            """SELECT setval(
                   pg_get_serial_sequence('query_audit', 'id'),
                   GREATEST(COALESCE((SELECT MAX(id) FROM query_audit), 1), 1),
                   EXISTS (SELECT 1 FROM query_audit)
               )"""
        )
    return len(records)
