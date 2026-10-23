"""CLI entry point for Google Drive synchronization.

Usage from the repository root:
    python -m backend.sync_drive                 # Full inventory sync
    python -m backend.sync_drive --file FILE_ID  # Ingest/retry one Drive file
    python -m backend.sync_drive --status        # Show registry summary
    python -m backend.sync_drive --retry-failed  # Retry failed files
"""
from __future__ import annotations

import argparse
import json

from backend.app.core.logging import configure_logging


def _is_failure(result: dict) -> bool:
    return result.get("status") in {"error", "failed", "partial"}


def main() -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description="Google Drive → PostgreSQL + Qdrant ingestion")
    parser.add_argument("--file", type=str, help="Ingest/retry a single Drive file ID")
    parser.add_argument("--status", action="store_true", help="Show ingestion summary")
    parser.add_argument("--retry-failed", action="store_true", help="Retry all failed files")
    args = parser.parse_args()

    from backend.app.core.db import close_pool
    from backend.app.services.audit import init_db as init_audit_db
    from backend.app.services.ingestion_registry import (
        get_all_file_records,
        get_ingestion_summary,
        init_ingestion_db,
    )

    try:
        init_audit_db()
        init_ingestion_db()

        if args.status:
            print(json.dumps(get_ingestion_summary(), indent=2, default=str))
            return 0

        if args.file:
            from backend.app.services.drive_ingestion import ingest_drive_file

            result = ingest_drive_file(args.file)
            print(json.dumps(result, indent=2, default=str))
            return 1 if _is_failure(result) else 0

        if args.retry_failed:
            from backend.app.services.drive_ingestion import retry_failed_file

            records = get_all_file_records()
            failed = [record for record in records if record["status"] == "failed"]
            print(f"Retrying {len(failed)} failed files...")
            failures = 0
            for record in failed:
                result = retry_failed_file(record["drive_file_id"])
                print(f"  {record['filename']}: {result.get('status', 'unknown')}")
                failures += int(_is_failure(result))
            print(json.dumps({"retried": len(failed), "failed": failures}, indent=2))
            return 1 if failures else 0

        from backend.app.services.drive_ingestion import sync_google_drive

        print("Starting Google Drive sync...")
        result = sync_google_drive()
        print(json.dumps(result, indent=2, default=str))
        return 1 if result.get("status") != "completed" or result.get("failed", 0) else 0
    finally:
        close_pool()


if __name__ == "__main__":
    raise SystemExit(main())
