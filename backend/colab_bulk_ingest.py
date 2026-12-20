from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path


def _configure_environment(args: argparse.Namespace) -> None:
    """Set paths before importing application modules that cache settings."""
    root = Path(args.project_root).resolve()
    os.environ.setdefault("DRIVE_TEMP_DIR", str(root / "data" / "drive_tmp"))

    if args.qdrant_collection:
        os.environ["QDRANT_COLLECTION_NAME"] = args.qdrant_collection
    if args.google_root_folder:
        os.environ["GOOGLE_DRIVE_ROOT_FOLDER_ID"] = args.google_root_folder
    if args.ignored_folder_ids is not None:
        os.environ["GOOGLE_DRIVE_IGNORED_FOLDER_IDS"] = args.ignored_folder_ids
    if args.service_account:
        os.environ["GOOGLE_SERVICE_ACCOUNT_FILE"] = args.service_account


def _validate_registry() -> dict:
    """Validate indexed PostgreSQL registry rows and return a compact summary."""
    from backend.app.services.ingestion_registry import get_all_file_records

    rows = [row for row in get_all_file_records() if row.get("status") == "indexed"]
    mismatches = [
        {
            "file_id": row["drive_file_id"],
            "filename": row["filename"],
            "expected": row["expected_chunk_count"],
            "indexed": row["indexed_chunk_count"],
        }
        for row in rows
        if row["expected_chunk_count"] != row["indexed_chunk_count"]
    ]
    return {
        "indexed_files": len(rows),
        "registry_count_mismatches": mismatches,
        "database": "Neon PostgreSQL",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        default=".",
        help="Repository root. Defaults to the current directory.",
    )
    parser.add_argument(
        "--qdrant-collection",
        help="Override QDRANT_COLLECTION_NAME for this run.",
    )
    parser.add_argument(
        "--google-root-folder",
        help="Override GOOGLE_DRIVE_ROOT_FOLDER_ID for this run.",
    )
    parser.add_argument(
        "--ignored-folder-ids",
        help=(
            "Comma-separated Google Drive folder IDs to skip, including all "
            "nested files and subfolders."
        ),
    )
    parser.add_argument(
        "--service-account",
        help="Override GOOGLE_SERVICE_ACCOUNT_FILE for this run.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help=(
            "Return success when ingestion completes and registry validation "
            "passes, even if individual files fail."
        ),
    )
    args = parser.parse_args()

    _configure_environment(args)
    root = Path(args.project_root).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    # Imports must happen after environment configuration because settings are
    # cached by the application modules.
    from backend.app.core.config import get_settings
    from backend.app.rag.vectorstore import ensure_collection, get_embedding_model_name
    from backend.app.services.audit import init_db as init_audit_db
    from backend.app.services.drive_ingestion import sync_google_drive
    from backend.app.services.ingestion_registry import get_ingestion_summary, init_ingestion_db

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    settings = get_settings()
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is required; configure Neon PostgreSQL")
    for provider in filter(
        None, (settings.embedding_provider, settings.embedding_fallback_provider)
    ):
        key_name = "OPENROUTER_API_KEY" if provider == "openrouter" else "NVIDIA_API_KEY"
        key = settings.openrouter_api_key if provider == "openrouter" else settings.nvidia_api_key
        if not key.strip():
            raise RuntimeError(f"{key_name} is required for the configured {provider} embedding provider")
    if not settings.google_drive_root_folder_id:
        raise RuntimeError("GOOGLE_DRIVE_ROOT_FOLDER_ID is required")
    if not settings.qdrant_url or not settings.qdrant_collection_name:
        raise RuntimeError("QDRANT_URL and QDRANT_COLLECTION_NAME are required")
    if settings.google_drive_auth_mode.lower() != "oauth" and not (
        settings.google_service_account_json.strip()
        or (
            settings.google_service_account_file
            and Path(settings.google_service_account_file).is_file()
        )
    ):
        raise RuntimeError(
            "Configure GOOGLE_SERVICE_ACCOUNT_JSON or GOOGLE_SERVICE_ACCOUNT_FILE, "
            "or explicitly choose OAuth for local use"
        )

    Path(settings.drive_temp_dir).mkdir(parents=True, exist_ok=True)

    # Initializes the central Neon tables; it does not alter existing chat history.
    init_audit_db()
    init_ingestion_db()
    ensure_collection()

    logging.info(
        "Starting bulk sync: collection=%s, embedding_model=%s, "
        "embedding_batch_size=%s, root_folder=%s, ignored_folder_ids=%s",
        settings.qdrant_collection_name,
        get_embedding_model_name(),
        settings.embedding_batch_size,
        settings.google_drive_root_folder_id,
        settings.google_drive_ignored_folder_ids or "(none)",
    )
    result = sync_google_drive()
    registry = get_ingestion_summary()
    validation = _validate_registry()

    print(
        json.dumps(
            {
                "sync_result": result,
                "ingestion_summary": registry,
                "registry_validation": validation,
                "database": "Neon PostgreSQL (ingestion registry and chat audit tables)",
            },
            indent=2,
            default=str,
        )
    )

    # A failed overall sync is always a failure, regardless of --allow-partial.
    if result.get("status") != "completed":
        logging.error("Ingestion did not complete successfully.")
        return 1

    # Registry inconsistencies are always failures, regardless of --allow-partial.
    if validation["registry_count_mismatches"]:
        logging.error(
            "Registry validation failed: %d mismatch(es) found.",
            len(validation["registry_count_mismatches"]),
        )
        return 2

    failed_count = int(result.get("failed", 0) or 0)
    if failed_count:
        logging.warning(
            "%d file(s) did not finish successfully. Review the file-level errors "
            "and retry files that can be processed.",
            failed_count,
        )

        if not args.allow_partial:
            return 3

        logging.warning(
            "Partial ingestion accepted because --allow-partial was supplied. "
            "Failed files remain unresolved and were not marked successful by this option."
        )

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        logging.exception("Colab bulk ingestion failed")
        raise
