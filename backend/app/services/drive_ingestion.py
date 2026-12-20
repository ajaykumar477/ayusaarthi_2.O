"""
Drive ingestion orchestrator.

Implements:
  - ingest_drive_file(file_id)  — process a single Drive file
  - sync_google_drive()         — incremental bulk sync
  - retry_failed_file(file_id)  — retry a previously failed file

All operations are idempotent, incremental, and resumable.
"""
import hashlib
import logging
import threading
import uuid
from pathlib import Path
from typing import Optional

from backend.app.core.config import get_settings
from backend.app.services.google_drive import GoogleDriveService, DriveFile
from backend.app.services.ingestion import (
    load_bytes,
    chunk_documents,
    build_qdrant_payload,
    SUPPORTED,
    GOOGLE_EXPORT_MAP,
)
from backend.app.services.ingestion_registry import (
    get_file_record,
    get_all_file_records,
    upsert_file_record,
    update_file_status,
    get_chunk_records,
    upsert_chunk_record,
    delete_chunk_records,
    get_indexed_chunk_count,
    get_all_tracked_file_ids,
    mark_files_missing,
    get_ingestion_summary,
    STATUS_PENDING,
    STATUS_PROCESSING,
    STATUS_INDEXED,
    STATUS_FAILED,
    STATUS_NEEDS_UPDATE,
    STATUS_MISSING,
    STATUS_IGNORED,
)
from backend.app.rag.vectorstore import (
    embed_documents,
    get_embedding_model_name,
    upsert_points,
    points_exist,
    delete_points,
    delete_points_by_file_id,
    ensure_collection,
    get_file_points,
)

logger = logging.getLogger(__name__)
settings = get_settings()

# Global lock to prevent concurrent sync runs
_sync_lock = threading.Lock()


def _content_hash(content: bytes) -> str:
    """SHA-256 hex digest of raw content."""
    return hashlib.sha256(content).hexdigest()


def _chunk_hash(text: str) -> str:
    """SHA-256 hex digest of chunk text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _deterministic_point_id(drive_file_id: str, content_hash: str, chunk_index: int) -> str:
    """
    Generate a deterministic, version-aware Qdrant point ID.

    Based on file_id + content_hash + chunk_index so the same content
    always produces the same point ID, making upserts idempotent.
    """
    raw = f"{drive_file_id}:{content_hash}:{chunk_index}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, raw))


def _is_supported_mime(mime_type: str, filename: str) -> bool:
    """Check if a file is supported for text extraction."""
    if mime_type in GOOGLE_EXPORT_MAP:
        return True
    suffix = Path(filename).suffix.lower()
    return suffix in SUPPORTED


def _effective_suffix(mime_type: str, filename: str) -> str:
    """Determine the file extension for extraction."""
    if mime_type in GOOGLE_EXPORT_MAP:
        return GOOGLE_EXPORT_MAP[mime_type][1]
    return Path(filename).suffix.lower()


def _indexed_points_are_present(file_id: str, content_hash: str, expected_count: int = 0) -> bool:
    """Check that the complete registered chunk set still exists in Qdrant."""
    chunks = get_chunk_records(file_id, content_hash)
    point_ids = [chunk["point_id"] for chunk in chunks if chunk["point_id"]]
    required_count = expected_count or len(chunks)
    return (
        required_count > 0
        and len(chunks) == required_count
        and len(point_ids) == required_count
        and len(points_exist(point_ids)) == required_count
    )


def _refresh_indexed_file_metadata(file_id: str, drive_file: DriveFile, existing: dict) -> None:
    """Refresh Drive metadata without changing a verified vector index."""
    upsert_file_record(
        drive_file_id=file_id,
        filename=drive_file.name,
        mime_type=drive_file.mime_type,
        folder_path=drive_file.folder_path,
        modified_time=drive_file.modified_time,
        source_checksum=drive_file.md5_checksum,
        content_hash=str(existing.get("content_hash") or ""),
        status=STATUS_INDEXED,
        expected_chunk_count=int(existing.get("expected_chunk_count") or 0),
        indexed_chunk_count=int(existing.get("indexed_chunk_count") or 0),
        embedding_model=get_embedding_model_name(),
        web_view_link=drive_file.web_view_link,
    )


# ---------------------------------------------------------------------------
#  Single-file ingestion
# ---------------------------------------------------------------------------

def ingest_drive_file(
    file_id: str,
    drive_file: Optional[DriveFile] = None,
    drive_service: Optional[GoogleDriveService] = None,
) -> dict:
    """
    Ingest a single Google Drive file. Handles:
      - New files → full ingest
      - Changed files → re-ingest with safe version replacement
      - Incomplete files → resume missing chunks only

    Returns a status dict.
    """
    svc = drive_service or GoogleDriveService()

    # 1. Fetch metadata from Drive if not provided
    if drive_file is None:
        files = svc.discover_files()
        drive_file = next((f for f in files if f.file_id == file_id), None)
        if drive_file is None:
            return {"status": "error", "file_id": file_id, "message": "File not found in Drive"}

    filename = drive_file.name
    mime_type = drive_file.mime_type

    if drive_file.ignored:
        delete_points_by_file_id(file_id)
        delete_chunk_records(file_id)
        upsert_file_record(
            drive_file_id=file_id,
            filename=filename,
            mime_type=mime_type,
            folder_path=drive_file.folder_path,
            modified_time=drive_file.modified_time,
            source_checksum=drive_file.md5_checksum,
            web_view_link=drive_file.web_view_link,
            status=STATUS_IGNORED,
            last_error="Excluded by GOOGLE_DRIVE_IGNORED_FOLDER_IDS",
            embedding_model=get_embedding_model_name(),
        )
        return {"status": "ignored", "file_id": file_id, "filename": filename}

    # 2. Check if format is supported
    if not _is_supported_mime(mime_type, filename):
        upsert_file_record(
            drive_file_id=file_id,
            filename=filename,
            mime_type=mime_type,
            folder_path=drive_file.folder_path,
            modified_time=drive_file.modified_time,
            source_checksum=drive_file.md5_checksum,
            web_view_link=drive_file.web_view_link,
            status=STATUS_FAILED,
            last_error=f"Unsupported file type: {mime_type}",
            embedding_model=get_embedding_model_name(),
        )
        logger.warning("Skipping unsupported file: %s (%s)", filename, mime_type)
        return {"status": "skipped_unsupported", "file_id": file_id, "filename": filename}

    existing_record = None
    try:
        ensure_collection()
        # Read the pre-processing registry record before changing status. The previous
        # version/status is needed to detect unchanged files and retire old versions safely.
        existing_record = get_file_record(file_id)

        # Fast path: unchanged Drive metadata + an indexed registry + verified Qdrant points.
        # This avoids downloading hundreds of unchanged files on every scheduled sync.
        if (
            existing_record
            and existing_record.get("status") == STATUS_INDEXED
            and drive_file.modified_time
            and existing_record.get("modified_time") == drive_file.modified_time
            and existing_record.get("source_checksum", "") == drive_file.md5_checksum
            and _indexed_points_are_present(
                file_id,
                str(existing_record.get("content_hash") or ""),
                int(existing_record.get("expected_chunk_count") or 0),
            )
        ):
            _refresh_indexed_file_metadata(file_id, drive_file, existing_record)
            return {"status": "skipped_unchanged", "file_id": file_id, "filename": filename}

        if existing_record:
            update_file_status(file_id, STATUS_PROCESSING)

        # 4. Download / export content
        logger.info("Downloading: %s (%s)", filename, file_id)
        content_bytes, export_suffix = svc.download_file(file_id, mime_type)

        if not content_bytes or len(content_bytes) == 0:
            upsert_file_record(
                drive_file_id=file_id, filename=filename, mime_type=mime_type,
                folder_path=drive_file.folder_path, modified_time=drive_file.modified_time,
                source_checksum=drive_file.md5_checksum, web_view_link=drive_file.web_view_link,
                status=STATUS_FAILED, last_error="File is empty",
                embedding_model=get_embedding_model_name(),
            )
            return {"status": "skipped_empty", "file_id": file_id, "filename": filename}

        c_hash = _content_hash(content_bytes)
        effective_name = filename + export_suffix if export_suffix else filename

        # 5. Content-level check: metadata may have changed (e.g. rename) while
        # extracted content stayed the same. Keep verified vectors and refresh metadata.
        existing = existing_record
        if (
            existing
            and existing.get("content_hash") == c_hash
            and existing.get("status") == STATUS_INDEXED
            and _indexed_points_are_present(
                file_id, c_hash, int(existing.get("expected_chunk_count") or 0)
            )
        ):
            _refresh_indexed_file_metadata(file_id, drive_file, existing)
            update_file_status(
                file_id,
                STATUS_INDEXED,
                indexed_chunk_count=int(existing.get("indexed_chunk_count") or 0),
                expected_chunk_count=int(existing.get("expected_chunk_count") or 0),
                last_success=True,
            )
            logger.info("Content unchanged and Qdrant points verified: %s", filename)
            return {"status": "skipped_unchanged", "file_id": file_id, "filename": filename}
        elif existing and existing.get("content_hash") == c_hash and existing.get("status") == STATUS_INDEXED:
            logger.warning("Content unchanged but registered Qdrant points are missing/incomplete; resuming: %s", filename)

        # If not tracked in PostgreSQL yet, reconcile any existing Qdrant points.
        if existing is None:
            existing_points = get_file_points(file_id)
            existing_hashes = {
                point["payload"].get("content_hash")
                for point in existing_points
            }
            if existing_points and existing_hashes == {c_hash}:
                logger.info(
                    "Rebuilding registry for %s from %d matching Qdrant chunks",
                    filename,
                    len(existing_points),
                )
                upsert_file_record(
                    drive_file_id=file_id, filename=filename, mime_type=mime_type,
                    folder_path=drive_file.folder_path, modified_time=drive_file.modified_time,
                    source_checksum=drive_file.md5_checksum, content_hash=c_hash,
                    status=STATUS_INDEXED, expected_chunk_count=len(existing_points),
                    indexed_chunk_count=len(existing_points), embedding_model=get_embedding_model_name(),
                    web_view_link=drive_file.web_view_link,
                )
                for point in existing_points:
                    payload = point["payload"]
                    chunk_index = int(payload.get("chunk_index", payload.get("chunk_order", payload.get("chunk_id", 0))))
                    chunk_text = payload.get("page_content") or payload.get("chunk_text") or ""
                    upsert_chunk_record(
                        drive_file_id=file_id,
                        content_hash=c_hash,
                        chunk_index=chunk_index,
                        chunk_hash=_chunk_hash(chunk_text),
                        point_id=point["point_id"],
                        status=STATUS_INDEXED,
                    )
                return {"status": "reconciled", "file_id": file_id, "filename": filename}
            if existing_points:
                logger.warning(
                    "Removing %d stale or unverifiable Qdrant points for %s",
                    len(existing_points),
                    filename,
                )
                delete_points([point["point_id"] for point in existing_points])

        is_update = bool(existing and existing.get("content_hash") and existing["content_hash"] != c_hash)
        old_content_hash = existing["content_hash"] if is_update else None

        # 6. Extract text
        logger.info("Extracting text: %s", effective_name)
        docs = load_bytes(content_bytes, effective_name, mime_type)
        if not docs or all(not d.page_content.strip() for d in docs):
            upsert_file_record(
                drive_file_id=file_id, filename=filename, mime_type=mime_type,
                folder_path=drive_file.folder_path, modified_time=drive_file.modified_time,
                source_checksum=drive_file.md5_checksum, content_hash=c_hash,
                web_view_link=drive_file.web_view_link,
                status=STATUS_FAILED, last_error="No text content extracted",
                embedding_model=get_embedding_model_name(),
            )
            return {"status": "skipped_no_text", "file_id": file_id, "filename": filename}

        # 7. Chunk
        chunks = chunk_documents(docs)
        total_chunks = len(chunks)
        logger.info("Chunked %s → %d chunks", filename, total_chunks)

        # Create the parent row before inserting chunk rows. PostgreSQL enforces the
        # foreign key from ingestion_chunks to ingestion_files.
        upsert_file_record(
            drive_file_id=file_id, filename=filename, mime_type=mime_type,
            folder_path=drive_file.folder_path, modified_time=drive_file.modified_time,
            source_checksum=drive_file.md5_checksum, content_hash=c_hash,
            status=STATUS_PROCESSING, expected_chunk_count=total_chunks,
            indexed_chunk_count=0, embedding_model=get_embedding_model_name(),
            web_view_link=drive_file.web_view_link,
        )

        # 8. Determine which chunks need embedding
        chunk_point_ids = []
        for i, chunk in enumerate(chunks):
            pid = _deterministic_point_id(file_id, c_hash, i)
            chunk_point_ids.append(pid)

        # Check which points already exist (for resume)
        existing_points = points_exist(chunk_point_ids)
        missing_indices = [i for i, pid in enumerate(chunk_point_ids) if pid not in existing_points]

        if not missing_indices:
            # All chunks already indexed — just update registry
            upsert_file_record(
                drive_file_id=file_id, filename=filename, mime_type=mime_type,
                folder_path=drive_file.folder_path, modified_time=drive_file.modified_time,
                source_checksum=drive_file.md5_checksum, content_hash=c_hash,
                status=STATUS_INDEXED, expected_chunk_count=total_chunks,
                indexed_chunk_count=total_chunks, embedding_model=get_embedding_model_name(),
                web_view_link=drive_file.web_view_link,
            )
            for i in range(total_chunks):
                upsert_chunk_record(
                    drive_file_id=file_id, content_hash=c_hash, chunk_index=i,
                    chunk_hash=_chunk_hash(chunks[i].page_content),
                    point_id=chunk_point_ids[i], status=STATUS_INDEXED,
                )
            update_file_status(file_id, STATUS_INDEXED, indexed_chunk_count=total_chunks, last_success=True)
            logger.info("All chunks already present, verified: %s", filename)
            return {"status": "resumed_verified", "file_id": file_id, "filename": filename,
                    "total_chunks": total_chunks, "new_chunks": 0}

        # 9. Embed only missing chunks
        missing_texts = [chunks[i].page_content for i in missing_indices]
        logger.info("Embedding %d/%d chunks for %s", len(missing_indices), total_chunks, filename)
        missing_vectors = embed_documents(missing_texts)

        # 10. Build payloads and upsert
        missing_ids = [chunk_point_ids[i] for i in missing_indices]
        payloads = []
        for idx, i in enumerate(missing_indices):
            chunk = chunks[i]
            chunk_order = i + 1
            payload = build_qdrant_payload(
                chunk,
                document_id=file_id,
                chunk_order=chunk_order,
                folder_path=drive_file.folder_path,
                content_hash=c_hash,
            )
            payloads.append(payload)

        upsert_points(missing_ids, missing_vectors, payloads)

        # 11. Verify upsert
        newly_present = points_exist(missing_ids)
        success_count = len(newly_present)
        total_indexed = len(existing_points) + success_count

        # 12. Update chunk records
        for idx, i in enumerate(missing_indices):
            chunk_status = STATUS_INDEXED if missing_ids[idx] in newly_present else STATUS_FAILED
            upsert_chunk_record(
                drive_file_id=file_id, content_hash=c_hash, chunk_index=i,
                chunk_hash=_chunk_hash(chunks[i].page_content),
                point_id=chunk_point_ids[i], status=chunk_status,
            )
        # Also record existing chunks that were already indexed
        for i in range(total_chunks):
            if i not in missing_indices:
                upsert_chunk_record(
                    drive_file_id=file_id, content_hash=c_hash, chunk_index=i,
                    chunk_hash=_chunk_hash(chunks[i].page_content),
                    point_id=chunk_point_ids[i], status=STATUS_INDEXED,
                )

        # 13. Update file record
        if total_indexed == total_chunks:
            upsert_file_record(
                drive_file_id=file_id, filename=filename, mime_type=mime_type,
                folder_path=drive_file.folder_path, modified_time=drive_file.modified_time,
                source_checksum=drive_file.md5_checksum, content_hash=c_hash,
                status=STATUS_INDEXED, expected_chunk_count=total_chunks,
                indexed_chunk_count=total_indexed, embedding_model=get_embedding_model_name(),
                web_view_link=drive_file.web_view_link,
            )
            update_file_status(file_id, STATUS_INDEXED, indexed_chunk_count=total_indexed, last_success=True)

            # 14. If this was an update, remove old version's points
            if is_update and old_content_hash:
                old_chunks = get_chunk_records(file_id, old_content_hash)
                old_point_ids = [ch["point_id"] for ch in old_chunks if ch["point_id"]]
                if old_point_ids:
                    delete_points(old_point_ids)
                    logger.info("Removed %d obsolete points for previous version of %s", len(old_point_ids), filename)
                delete_chunk_records(file_id, old_content_hash)

            logger.info("Successfully indexed: %s (%d chunks)", filename, total_chunks)
            return {
                "status": "indexed",
                "file_id": file_id,
                "filename": filename,
                "total_chunks": total_chunks,
                "new_chunks": success_count,
                "resumed_chunks": len(existing_points),
            }
        else:
            upsert_file_record(
                drive_file_id=file_id, filename=filename, mime_type=mime_type,
                folder_path=drive_file.folder_path, modified_time=drive_file.modified_time,
                source_checksum=drive_file.md5_checksum, content_hash=c_hash,
                status=STATUS_FAILED, expected_chunk_count=total_chunks,
                indexed_chunk_count=total_indexed, embedding_model=get_embedding_model_name(),
                web_view_link=drive_file.web_view_link,
                last_error=f"Only {total_indexed}/{total_chunks} chunks indexed",
            )
            logger.warning("Partial indexing: %s (%d/%d chunks)", filename, total_indexed, total_chunks)
            return {
                "status": "partial",
                "file_id": file_id,
                "filename": filename,
                "total_chunks": total_chunks,
                "indexed_chunks": total_indexed,
            }

    except Exception as exc:
        error_msg = str(exc)[:500]
        logger.error("Failed to ingest %s: %s", filename, error_msg, exc_info=True)
        # Keep the previous content hash/chunk counts on transient failure. This is
        # needed to retire the old version after a later successful replacement.
        prior = existing_record or {}
        upsert_file_record(
            drive_file_id=file_id, filename=filename,
            mime_type=mime_type,
            folder_path=drive_file.folder_path if drive_file else str(prior.get("folder_path") or ""),
            modified_time=drive_file.modified_time if drive_file else str(prior.get("modified_time") or ""),
            source_checksum=drive_file.md5_checksum if drive_file else str(prior.get("source_checksum") or ""),
            content_hash=str(prior.get("content_hash") or ""),
            expected_chunk_count=int(prior.get("expected_chunk_count") or 0),
            indexed_chunk_count=int(prior.get("indexed_chunk_count") or 0),
            web_view_link=drive_file.web_view_link if drive_file else str(prior.get("web_view_link") or ""),
            status=STATUS_FAILED, last_error=error_msg,
            embedding_model=get_embedding_model_name(),
        )
        return {"status": "failed", "file_id": file_id, "filename": filename, "error": error_msg}


# ---------------------------------------------------------------------------
#  Bulk synchronization
# ---------------------------------------------------------------------------

def sync_google_drive() -> dict:
    """
    Discover files in the configured Drive root folder and synchronize
    the vector store. Incremental: only processes new, changed, or
    incomplete files.

    Returns a sync summary.
    """
    if not _sync_lock.acquire(blocking=False):
        return {"status": "already_running", "message": "A sync is already in progress"}

    try:
        return _sync_google_drive_inner()
    finally:
        _sync_lock.release()


def get_drive_inventory_status() -> dict:
    """Compare the current Drive inventory with the local ingestion registry."""
    svc = GoogleDriveService()
    drive_files = svc.discover_files()
    records = {record["drive_file_id"]: record for record in get_all_file_records()}
    discovered_ids = {drive_file.file_id for drive_file in drive_files}
    not_registered = [
        {"file_id": drive_file.file_id, "filename": drive_file.name}
        for drive_file in drive_files
        if drive_file.file_id not in records
    ]
    tracked_not_in_drive = [
        {
            "file_id": file_id,
            "filename": record["filename"],
            "status": record["status"],
        }
        for file_id, record in records.items()
        if file_id not in discovered_ids and record["status"] != STATUS_MISSING
    ]
    return {
        "drive_files": len(drive_files),
        "tracked_files": len(records),
        "not_registered": not_registered,
        "tracked_not_in_drive": tracked_not_in_drive,
        "summary": get_ingestion_summary(),
    }


def _sync_google_drive_inner() -> dict:
    svc = GoogleDriveService()
    summary = {
        "discovered": 0,
        "new_indexed": 0,
        "updated": 0,
        "skipped_unchanged": 0,
        "skipped_unsupported": 0,
        "ignored": 0,
        "resumed": 0,
        "failed": 0,
        "missing_detected": 0,
        "total_chunks_indexed": 0,
        "errors": [],
    }

    # 0. Ensure target Qdrant collection exists
    try:
        ensure_collection()
    except Exception as exc:
        error_msg = f"Failed to initialize Qdrant collection: {exc}"
        logger.error(error_msg)
        summary["errors"].append(error_msg)
        summary["status"] = "vectorstore_init_failed"
        return summary

    # 1. Discover files
    try:
        drive_files = svc.discover_files()
    except Exception as exc:
        error_msg = f"Drive discovery failed: {exc}"
        logger.error(error_msg)
        summary["errors"].append(error_msg)
        summary["status"] = "discovery_failed"
        return summary

    summary["discovered"] = len(drive_files)
    discovered_ids = {f.file_id for f in drive_files}
    logger.info("Discovered %d files in Google Drive", len(drive_files))

    # 2. Process each file
    for df in drive_files:
        existing = get_file_record(df.file_id)

        if df.ignored:
            result = ingest_drive_file(df.file_id, drive_file=df, drive_service=svc)
            if result.get("status") == "ignored":
                summary["ignored"] = summary.get("ignored", 0) + 1
            continue

        # Check if file needs processing
        if existing:
            if existing["status"] == STATUS_INDEXED:
                # Check if content changed (using Drive checksum or modifiedTime)
                if (
                    existing["source_checksum"]
                    and df.md5_checksum
                    and existing["source_checksum"] == df.md5_checksum
                ):
                    if _indexed_points_are_present(df.file_id, existing["content_hash"]):
                        # The content may be unchanged while the Drive name or path changed.
                        # Refresh registry metadata before skipping embedding work.
                        _refresh_indexed_file_metadata(df.file_id, df, existing)
                        summary["skipped_unchanged"] += 1
                        continue
                    logger.warning(
                        "Indexed file %s has missing Qdrant points; re-ingesting",
                        df.name,
                    )
                elif (
                    existing["modified_time"]
                    and df.modified_time
                    and existing["modified_time"] == df.modified_time
                    and not df.md5_checksum  # Google Workspace files have no md5
                ):
                    if _indexed_points_are_present(df.file_id, existing["content_hash"]):
                        # The content may be unchanged while the Drive name or path changed.
                        # Refresh registry metadata before skipping embedding work.
                        _refresh_indexed_file_metadata(df.file_id, df, existing)
                        summary["skipped_unchanged"] += 1
                        continue
                    logger.warning(
                        "Indexed file %s has missing Qdrant points; re-ingesting",
                        df.name,
                    )
                # Metadata changed — needs re-check (content hash will decide in ingest)

            elif existing["status"] == STATUS_MISSING:
                # File reappeared
                pass

        # Ingest the file
        result = ingest_drive_file(df.file_id, drive_file=df, drive_service=svc)
        status = result.get("status", "unknown")

        if status == "indexed":
            if existing and existing["status"] == STATUS_INDEXED:
                summary["updated"] += 1
            else:
                summary["new_indexed"] += 1
            summary["total_chunks_indexed"] += result.get("new_chunks", 0)
        elif status == "reconciled":
            summary["resumed"] += 1
        elif status == "skipped_unchanged":
            summary["skipped_unchanged"] += 1
        elif status == "skipped_unsupported":
            summary["skipped_unsupported"] += 1
        elif status == "resumed_verified":
            summary["resumed"] += 1
        elif status in ("failed", "partial", "skipped_empty", "skipped_no_text"):
            summary["failed"] += 1
            if result.get("error"):
                summary["errors"].append(f"{df.name}: {result['error']}")
        elif status == "error":
            summary["failed"] += 1
            summary["errors"].append(f"{df.name}: {result.get('message', 'unknown')}")

    # 3. Detect removed files (only after successful discovery)
    tracked_ids = get_all_tracked_file_ids()
    removed_ids = tracked_ids - discovered_ids
    # Exclude already-missing files
    newly_missing = set()
    for rid in removed_ids:
        rec = get_file_record(rid)
        if rec and rec["status"] != STATUS_MISSING:
            newly_missing.add(rid)

    if newly_missing:
        if settings.drive_delete_policy == "delete":
            # Actually remove vectors
            for rid in newly_missing:
                deleted = delete_points_by_file_id(rid)
                logger.info("Deleted %d points for removed file %s", deleted, rid)
                delete_chunk_records(rid)
            mark_files_missing(newly_missing)
            logger.info("Deleted vectors for %d removed files", len(newly_missing))
        else:
            # Just mark as missing
            mark_files_missing(newly_missing)
            logger.info("Marked %d files as missing (delete policy: mark)", len(newly_missing))
        summary["missing_detected"] = len(newly_missing)

    summary["status"] = "completed"
    logger.info(
        "Sync complete: %d discovered, %d new, %d updated, %d unchanged, %d failed, %d missing",
        summary["discovered"], summary["new_indexed"], summary["updated"],
        summary["skipped_unchanged"], summary["failed"], summary["missing_detected"],
    )
    return summary


# ---------------------------------------------------------------------------
#  Retry failed file
# ---------------------------------------------------------------------------

def retry_failed_file(file_id: str) -> dict:
    """Retry ingestion of a previously failed file."""
    record = get_file_record(file_id)
    if not record:
        return {"status": "error", "message": f"No record found for file {file_id}"}
    if record["status"] == STATUS_INDEXED:
        return {"status": "already_indexed", "file_id": file_id}

    logger.info("Retrying ingestion for file %s (%s)", record["filename"], file_id)
    return ingest_drive_file(file_id)
