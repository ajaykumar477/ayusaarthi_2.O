"""One-time import of legacy SQLite registry/audit records into Neon PostgreSQL.

Because the deployment targets a NEW Qdrant collection, imported file records are
reset to `pending` and old chunk point IDs are deliberately not trusted. Run this
once before the initial full Drive ingestion. The script refuses to run if the
PostgreSQL ingestion registry is already populated unless --force is supplied.
"""
from __future__ import annotations

import argparse
import json
import logging
import sqlite3
from pathlib import Path

from backend.app.core.config import BASE_DIR
from backend.app.core.db import get_pool, close_pool
from backend.app.services.audit import import_legacy_audit_rows, init_db
from backend.app.services.ingestion_registry import (
    STATUS_PENDING,
    delete_chunk_records,
    get_all_file_records,
    get_ingestion_summary,
    init_ingestion_db,
    upsert_file_record,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _read_rows(db_path: Path, table: str) -> list[dict]:
    if not db_path.exists():
        logger.warning("Legacy SQLite file does not exist; skipping: %s", db_path)
        return []
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    try:
        tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if table not in tables:
            logger.warning("Table %s is not present in %s; skipping", table, db_path)
            return []
        return [dict(row) for row in con.execute(f'SELECT * FROM "{table}"').fetchall()]
    finally:
        con.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ingestion-db", default=str(BASE_DIR / "data" / "ingestion.db"))
    parser.add_argument("--audit-db", default=str(BASE_DIR / "data" / "audit.db"))
    parser.add_argument("--force", action="store_true", help="Allow resetting ingestion metadata when Neon already has file records")
    args = parser.parse_args()

    init_db()
    init_ingestion_db()
    current_summary = get_ingestion_summary()
    if current_summary["total_files"] and not args.force:
        raise RuntimeError(
            f"Neon already contains {current_summary['total_files']} ingestion file records. "
            "Refusing to reset them; use --force only if you intend to make them pending for a full reindex."
        )
    if current_summary["total_files"] and args.force:
        logger.warning("--force supplied: resetting existing Neon file records to pending and discarding their chunk registry rows")
        for current_record in get_all_file_records():
            upsert_file_record(
                drive_file_id=current_record["drive_file_id"],
                filename=current_record["filename"],
                mime_type=current_record.get("mime_type", ""),
                folder_path=current_record.get("folder_path", ""),
                modified_time=current_record.get("modified_time", ""),
                source_checksum=current_record.get("source_checksum", ""),
                content_hash=current_record.get("content_hash", ""),
                status=STATUS_PENDING,
                expected_chunk_count=0,
                indexed_chunk_count=0,
                embedding_model=current_record.get("embedding_model", "nvidia/nemotron-3.5-embed-1b"),
                web_view_link=current_record.get("web_view_link", ""),
                last_error="Scheduled for reindexing in the new Qdrant collection",
            )
            delete_chunk_records(current_record["drive_file_id"])

    ingestion_path = Path(args.ingestion_db).expanduser().resolve()
    audit_path = Path(args.audit_db).expanduser().resolve()
    old_files = _read_rows(ingestion_path, "ingestion_files")
    migrated_files = 0
    for row in old_files:
        file_id = str(row.get("drive_file_id") or "").strip()
        if not file_id:
            continue
        upsert_file_record(
            drive_file_id=file_id,
            filename=str(row.get("filename") or file_id),
            mime_type=str(row.get("mime_type") or ""),
            folder_path=str(row.get("folder_path") or ""),
            modified_time=str(row.get("modified_time") or ""),
            source_checksum=str(row.get("source_checksum") or ""),
            content_hash=str(row.get("content_hash") or ""),
            status=STATUS_PENDING,
            expected_chunk_count=0,
            indexed_chunk_count=0,
            embedding_model=str(row.get("embedding_model") or "nvidia/nemotron-3.5-embed-1b"),
            web_view_link=str(row.get("web_view_link") or ""),
            last_error="Scheduled for reindexing in the new Qdrant collection",
        )
        # The old point IDs belong to the previous collection and must not be reused.
        delete_chunk_records(file_id)
        migrated_files += 1

    old_audits = _read_rows(audit_path, "query_audit")
    migrated_audits = import_legacy_audit_rows(old_audits)
    logger.info(
        "Migration complete: %d file records staged for reindexing; %d audit rows considered.",
        migrated_files,
        migrated_audits,
    )
    logger.info("Current Neon ingestion summary: %s", json.dumps(get_ingestion_summary(), default=str))
    close_pool()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
