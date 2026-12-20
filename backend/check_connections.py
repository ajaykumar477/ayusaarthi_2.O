"""Preflight check for Neon, Qdrant Cloud, and remote embeddings.

Run from the repository root after configuring the environment variables:
    python -m backend.check_connections

This creates the configured Qdrant collection if it does not exist, but does not
insert test points or modify existing vectors. One embedding request is sent.
"""
from __future__ import annotations

import json
import logging

from backend.app.core.config import get_settings
from backend.app.core.db import close_pool, get_pool
from backend.app.rag.vectorstore import (
    embed_documents,
    ensure_collection,
    get_embedding_model_name,
    get_qdrant_client,
)
from backend.app.services.audit import init_db
from backend.app.services.ingestion_registry import init_ingestion_db


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    settings = get_settings()
    result: dict[str, object] = {"checks": {}}
    checks = result["checks"]
    assert isinstance(checks, dict)

    try:
        if not settings.database_url:
            raise RuntimeError("DATABASE_URL is required")
        with get_pool().connection() as con:
            con.execute("SELECT 1")
        init_db()
        init_ingestion_db()
        checks["neon_postgresql"] = "ok"

        if not settings.qdrant_url:
            raise RuntimeError("QDRANT_URL is required")
        ensure_collection()
        client = get_qdrant_client()
        collection_info = client.get_collection(settings.qdrant_collection_name)
        checks["qdrant_cloud"] = {
            "status": "ok",
            "collection": settings.qdrant_collection_name,
            "points_count": int(collection_info.points_count or 0),
            "vector_dimension": settings.embedding_dimension,
        }

        vectors = embed_documents(["Connection preflight for remote embeddings."])
        if len(vectors) != 1 or len(vectors[0]) != settings.embedding_dimension:
            raise RuntimeError("Remote embedding returned an unexpected vector shape")
        checks["remote_embeddings"] = {
            "status": "ok",
            "model": get_embedding_model_name(),
            "dimension": len(vectors[0]),
        }
        result["status"] = "ok"
        print(json.dumps(result, indent=2))
        return 0
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = str(exc)
        print(json.dumps(result, indent=2))
        return 1
    finally:
        close_pool()


if __name__ == "__main__":
    raise SystemExit(main())
