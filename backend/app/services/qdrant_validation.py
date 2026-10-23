"""Read-only validation for the canonical Qdrant chunk payload."""
from collections import defaultdict
import argparse
import json
import logging

from backend.app.core.config import get_settings
from backend.app.rag.vectorstore import get_qdrant_client

logger = logging.getLogger(__name__)

CANONICAL_KEYS = {
    "chunk_id",
    "document_id",
    "content_hash",
    "domain",
    "sub_domain",
    "chunk_type",
    "section_label",
    "chunk_order",
    "char_count",
    "chunk_text",
}


def validate_collection(limit: int = 100) -> dict:
    """Inspect up to ``limit`` points without changing the collection."""
    if limit < 1:
        raise ValueError("Validation limit must be at least 1")
    settings = get_settings()
    client = get_qdrant_client()
    collection = settings.qdrant_collection_name
    points = []
    offset = None
    while len(points) < limit:
        batch, offset = client.scroll(
            collection_name=collection,
            limit=min(100, limit - len(points)),
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        points.extend(batch)
        if offset is None or not batch:
            break

    missing_required = []
    unexpected_keys = []
    invalid_types = []
    invalid_text = []
    incorrect_char_counts = []
    missing_taxonomy = []
    invalid_chunk_ids = []
    by_document = defaultdict(list)

    for point in points:
        point_id = str(point.id)
        payload = dict(point.payload or {})
        missing = sorted(CANONICAL_KEYS - payload.keys())
        unexpected = sorted(payload.keys() - CANONICAL_KEYS)
        if missing:
            missing_required.append({"point_id": point_id, "keys": missing})
        if unexpected:
            unexpected_keys.append({"point_id": point_id, "keys": unexpected})

        if not isinstance(payload.get("chunk_id"), int) or isinstance(payload.get("chunk_id"), bool):
            invalid_types.append({"point_id": point_id, "field": "chunk_id"})
        if not isinstance(payload.get("chunk_order"), int) or isinstance(payload.get("chunk_order"), bool):
            invalid_types.append({"point_id": point_id, "field": "chunk_order"})
        if not isinstance(payload.get("char_count"), int) or isinstance(payload.get("char_count"), bool):
            invalid_types.append({"point_id": point_id, "field": "char_count"})
        if (
            isinstance(payload.get("chunk_id"), int)
            and isinstance(payload.get("chunk_order"), int)
            and payload["chunk_id"] != payload["chunk_order"]
        ):
            invalid_chunk_ids.append(point_id)
        for field in ("document_id", "content_hash", "domain", "sub_domain", "chunk_type", "section_label", "chunk_text"):
            if not isinstance(payload.get(field), str):
                invalid_types.append({"point_id": point_id, "field": field})

        text = payload.get("chunk_text")
        if not isinstance(text, str) or not text:
            invalid_text.append(point_id)
        elif payload.get("char_count") != len(text):
            incorrect_char_counts.append(point_id)
        if not payload.get("domain") or not payload.get("sub_domain"):
            missing_taxonomy.append(point_id)
        by_document[payload.get("document_id")].append(payload.get("chunk_order"))

    invalid_sequences = [
        {"document_id": document_id, "orders": orders}
        for document_id, orders in by_document.items()
        if any(not isinstance(order, int) or order < 1 for order in orders)
        or len(set(orders)) != len(orders)
    ]

    info = client.get_collection(collection)
    vector_config = info.config.params.vectors
    if isinstance(vector_config, dict):
        vector_dimension = next(iter(vector_config.values())).size
    else:
        vector_dimension = vector_config.size
    collection_dimension_mismatches = (
        [collection] if vector_dimension != settings.embedding_dimension else []
    )
    return {
        "collection": collection,
        "points_inspected": len(points),
        "inspection_limit": limit,
        "missing_required_keys": missing_required,
        "unexpected_payload_keys": unexpected_keys,
        "invalid_field_types": invalid_types,
        "empty_or_missing_chunk_text": invalid_text,
        "incorrect_character_counts": incorrect_char_counts,
        "chunk_id_order_mismatches": invalid_chunk_ids,
        "invalid_chunk_order_sequences": invalid_sequences,
        "chunk_order_validation": "sample-only; full contiguity requires inspecting every point",
        "missing_domain_or_sub_domain": missing_taxonomy,
        "collection_vector_dimension": vector_dimension,
        "configured_embedding_dimension": settings.embedding_dimension,
        "vector_dimension_mismatches": collection_dimension_mismatches,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate a bounded Qdrant payload sample")
    parser.add_argument("--limit", type=int, default=100, help="Maximum points to inspect")
    args = parser.parse_args()
    print(json.dumps(validate_collection(limit=args.limit), indent=2))
