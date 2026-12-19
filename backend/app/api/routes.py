"""
API routes for the Ayusaarthi.

Includes:
  - /api/health          — Health check
  - /api/chat            — Chat with the RAG agent
  - /api/ingest          — Upload and ingest a local file (existing)
  - /api/admin/drive/sync         — Trigger Google Drive sync
  - /api/admin/drive/ingest/{id}  — Ingest/retry a specific Drive file
  - /api/admin/ingestion/status   — Ingestion summary
  - /api/admin/ingestion/files/{id} — Single file status
"""
import logging
import secrets
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException, Header, BackgroundTasks, Request
from pydantic import BaseModel, Field
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from backend.app.core.config import get_settings
from backend.app.core.db import get_pool
from backend.app.rag.workflow import ask
from backend.app.rag.vectorstore import EmbeddingProviderError, add_documents
from backend.app.services.ingestion import load_file, load_bytes, chunk_documents, SUPPORTED
from backend.app.services.audit import write_audit

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")
settings = get_settings()


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=3000)
    language: str = Field(default="English", max_length=30)


# ---------------------------------------------------------------------------
#  Existing endpoints (preserved)
# ---------------------------------------------------------------------------

@router.get("/health")
def health():
    try:
        with get_pool().connection() as con:
            con.execute("SELECT 1")
        return {"status": "ok", "service": settings.app_name, "database": "connected"}
    except Exception as exc:
        logger.exception("Health check failed")
        raise HTTPException(status_code=503, detail="Backend is not ready; check database configuration") from exc


@router.post("/chat")
async def chat(request: Request):
    try:
        content_type = request.headers.get("content-type", "")
        attached_docs = []
        if content_type.startswith("multipart/form-data"):
            form = await request.form()
            payload = ChatRequest(
                question=str(form.get("question", "")),
                language=str(form.get("language", "English")),
            )
            upload = form.get("file")
            if upload is not None and hasattr(upload, "read"):
                content = await upload.read()
                if len(content) > 10 * 1024 * 1024:
                    raise HTTPException(status_code=413, detail="Attached files must be 10 MB or smaller")
                suffix = Path(upload.filename or "").suffix.lower()
                if suffix not in SUPPORTED:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Supported attachments: {', '.join(sorted(SUPPORTED))}",
                    )
                docs = load_bytes(content, upload.filename or "attachment" + suffix, upload.content_type or "")
                attached_docs = chunk_documents(docs)
                if not attached_docs:
                    raise HTTPException(status_code=422, detail="No text content could be extracted from the attachment")
        else:
            payload = ChatRequest.model_validate(await request.json())

        result = await run_in_threadpool(
            ask,
            payload.question,
            language=payload.language,
            attached_docs=attached_docs,
        )
        write_audit(payload.question, result["source_used"], result.get("trace", []))

        return {
            "answer": result["answer"],
            "source_used": result["source_used"],
            "trace": result.get("trace", []),
            "citations": result.get("citations", []),
            "rewritten_query": result.get("current_query", payload.question),
            "llm_calls": result.get("llm_calls", 0),
            "source_refinement_calls": result.get("source_refinement_calls", 0),
        }

    except HTTPException:
        raise
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except EmbeddingProviderError as exc:
        logger.exception("Chat retrieval embedding failed")
        raise HTTPException(
            status_code=503,
            detail="The retrieval service is temporarily unavailable, please try again in a few minutes",
        ) from exc
    except Exception as exc:
        logger.exception("Chat request failed")
        detail = (
            "Chat request failed. Check the backend logs for the traceback."
            if settings.app_env.lower() == "production"
            else str(exc)
        )
        raise HTTPException(status_code=500, detail=detail) from exc


@router.post("/ingest")
async def ingest(file: UploadFile = File(...), x_admin_key: str = Header(default="")):
    _verify_admin(x_admin_key)
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(status_code=400, detail=f"Supported: {', '.join(sorted(SUPPORTED))}")
    safe_filename = Path(file.filename or "upload").name
    content = await file.read()
    if not content:
        raise HTTPException(status_code=422, detail="The uploaded file is empty")
    try:
        docs = load_bytes(content, safe_filename, file.content_type or "")
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Unable to read uploaded file: {exc}") from exc
    chunks = chunk_documents(docs)
    if not chunks:
        raise HTTPException(status_code=422, detail="No text content could be extracted from the uploaded file")
    ids = await run_in_threadpool(add_documents, chunks)
    return {"message": "Document indexed", "file": safe_filename, "chunks": len(chunks), "ids_created": len(ids)}


# ---------------------------------------------------------------------------
#  Admin helper
# ---------------------------------------------------------------------------

def _verify_admin(x_admin_key: str):
    if not settings.admin_api_key:
        raise HTTPException(status_code=503, detail="Admin API is not configured: set ADMIN_API_KEY")
    if not secrets.compare_digest(x_admin_key, settings.admin_api_key):
        raise HTTPException(status_code=401, detail="Invalid admin key")


# ---------------------------------------------------------------------------
#  Google Drive sync endpoints
# ---------------------------------------------------------------------------

@router.post("/admin/drive/sync")
def drive_sync(
    background_tasks: BackgroundTasks,
    x_admin_key: str = Header(default=""),
):
    """Trigger a Google Drive synchronization (runs in background)."""
    _verify_admin(x_admin_key)

    from backend.app.services.drive_ingestion import sync_google_drive

    def run_sync() -> None:
        try:
            result = sync_google_drive()
            logger.info("Admin-triggered Google Drive sync finished: %s", result)
        except Exception:
            logger.exception("Admin-triggered Google Drive sync failed")

    background_tasks.add_task(run_sync)
    return {
        "status": "accepted",
        "message": "Google Drive sync started in the background. "
        "Poll /api/admin/ingestion/status for progress.",
    }


@router.post("/admin/drive/ingest/{file_id}")
def drive_ingest_file(
    file_id: str,
    x_admin_key: str = Header(default=""),
):
    """Ingest or retry a specific Google Drive file."""
    _verify_admin(x_admin_key)

    from backend.app.services.drive_ingestion import ingest_drive_file

    try:
        result = ingest_drive_file(file_id)
        return result
    except Exception as exc:
        logger.error("Drive ingest failed for %s: %s", file_id, exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/admin/ingestion/status")
def ingestion_status(x_admin_key: str = Header(default="")):
    """Return overall ingestion summary."""
    _verify_admin(x_admin_key)

    from backend.app.services.ingestion_registry import get_ingestion_summary

    return get_ingestion_summary()


@router.get("/admin/drive/status")
def drive_status(x_admin_key: str = Header(default="")):
    """Compare the live Drive inventory with the ingestion registry."""
    _verify_admin(x_admin_key)

    from backend.app.services.drive_ingestion import get_drive_inventory_status

    try:
        return get_drive_inventory_status()
    except Exception as exc:
        logger.error("Drive status check failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=502, detail=f"Unable to inspect Google Drive: {exc}") from exc


@router.get("/admin/ingestion/files/{file_id}")
def ingestion_file_status(
    file_id: str,
    x_admin_key: str = Header(default=""),
):
    """Return detailed status for a specific file."""
    _verify_admin(x_admin_key)

    from backend.app.services.ingestion_registry import get_file_record, get_chunk_records

    record = get_file_record(file_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"No record for file {file_id}")

    chunks = get_chunk_records(file_id, record.get("content_hash", ""))
    chunk_summary = {
        "total": len(chunks),
        "indexed": sum(1 for c in chunks if c["status"] == "indexed"),
        "pending": sum(1 for c in chunks if c["status"] == "pending"),
        "failed": sum(1 for c in chunks if c["status"] == "failed"),
    }
    record["chunk_details"] = chunk_summary
    return record


@router.post("/admin/drive/retry/{file_id}")
def drive_retry_file(
    file_id: str,
    x_admin_key: str = Header(default=""),
):
    """Retry a previously failed file."""
    _verify_admin(x_admin_key)

    from backend.app.services.drive_ingestion import retry_failed_file

    try:
        result = retry_failed_file(file_id)
        return result
    except Exception as exc:
        logger.error("Retry failed for %s: %s", file_id, exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
