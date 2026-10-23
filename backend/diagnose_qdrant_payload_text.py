"""Read-only scan of existing Qdrant payload text for IPR/AYUSH advertising provisions.

Run from the repository root:
    python -m backend.diagnose_qdrant_payload_text
    python -m backend.diagnose_qdrant_payload_text --terms advertis "drugs and magic remedies" "rule 170"

This script ONLY scrolls through Qdrant points. It does not insert, update, or delete
vectors, payloads, indexes, PostgreSQL rows, or source documents.
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from typing import Any

from backend.app.core.config import get_settings
from backend.app.rag.vectorstore import get_qdrant_client

DEFAULT_TERMS = [
    "advertis",  # matches advertising / advertisement / advertisements
    "objectionable advertisement",
    "drugs and magic remedies",
    "magic remedies",
    "misleading advertisement",
    "misleading claim",
    "rule 170",
    "advertisement of drugs",
    "advertising of ayush",
]


def _payload_text(payload: dict[str, Any]) -> str:
    for key in ("chunk_text", "page_content", "text", "content"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _excerpt(text: str, term: str, length: int = 420) -> str:
    lowered = text.casefold()
    pos = lowered.find(term.casefold())
    if pos < 0:
        # For a normalized search term like 'advertis', this is usually reachable;
        # otherwise just show the beginning of the matching chunk.
        pos = 0
    start = max(0, pos - 140)
    end = min(len(text), start + length)
    return " ".join(text[start:end].split())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--terms", nargs="+", default=DEFAULT_TERMS,
        help="Case-insensitive literal substrings to search for (default: AYUSH/IPR advertising terms).",
    )
    parser.add_argument("--page-size", type=int, default=256, help="Qdrant scroll page size (default: 256).")
    parser.add_argument("--examples-per-term", type=int, default=8, help="Maximum excerpts per search term (default: 8).")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    settings = get_settings()
    if not settings.qdrant_url:
        raise SystemExit("QDRANT_URL is missing from your environment.")
    collection = settings.qdrant_collection_name
    client = get_qdrant_client()

    # Optional read-only filename lookup from PostgreSQL, because some Qdrant
    # payloads carry document_id but omit a human-readable source filename.
    registry_names: dict[str, str] = {}
    try:
        from backend.app.services.ingestion_registry import get_all_file_records
        registry_names = {
            str(row.get("drive_file_id")): str(row.get("filename"))
            for row in get_all_file_records()
            if row.get("drive_file_id") and row.get("filename")
        }
    except Exception as exc:
        print(f"Note: PostgreSQL filename lookup unavailable ({type(exc).__name__}); document IDs will still be shown.")

    # Validate collection existence but never create or modify one.
    names = {item.name for item in client.get_collections().collections}
    if collection not in names:
        raise SystemExit(f"Collection '{collection}' does not exist. Check QDRANT_COLLECTION_NAME in .env.")

    terms = list(dict.fromkeys(term.strip().casefold() for term in args.terms if term.strip()))
    counts: Counter[str] = Counter()
    examples: dict[str, list[dict[str, Any]]] = {term: [] for term in terms}
    total_points = 0
    points_with_text = 0
    offset = None

    print(f"Read-only Qdrant payload scan\nCollection: {collection}\nTerms: {terms}\n")
    while True:
        points, offset = client.scroll(
            collection_name=collection,
            offset=offset,
            limit=max(1, min(args.page_size, 1000)),
            with_payload=True,
            with_vectors=False,
        )
        if not points:
            break
        total_points += len(points)
        for point in points:
            payload = dict(point.payload or {})
            text = _payload_text(payload)
            if not text:
                continue
            points_with_text += 1
            folded = text.casefold()
            for term in terms:
                if term in folded:
                    counts[term] += 1
                    if len(examples[term]) < max(1, args.examples_per_term):
                        examples[term].append({
                            "point_id": str(point.id),
                            "source": (
                                payload.get("source")
                                or payload.get("filename")
                                or payload.get("file_name")
                                or registry_names.get(str(payload.get("document_id", "")), "")
                            ),
                            "document_id": payload.get("document_id", ""),
                            "domain": payload.get("domain", ""),
                            "sub_domain": payload.get("sub_domain", ""),
                            "section_label": payload.get("section_label", ""),
                            "chunk_order": payload.get("chunk_order", payload.get("chunk_index", "")),
                            "excerpt": _excerpt(text, term),
                        })
        if offset is None:
            break
        print(f"Scanned {total_points} points...", flush=True)

    print("\n=== SUMMARY ===")
    print(json.dumps({
        "collection": collection,
        "total_points_scanned": total_points,
        "points_with_text": points_with_text,
        "term_match_counts": dict(counts),
        "note": "Counts are per chunk/point, not unique documents. Scan is read-only.",
    }, indent=2, ensure_ascii=False))

    for term in terms:
        print(f"\n=== TERM: {term!r} | matching points: {counts[term]} ===")
        if not examples[term]:
            print("No matching payload text found.")
            continue
        for index, item in enumerate(examples[term], start=1):
            print(f"\n[{index}] source={item['source']!r} document_id={item['document_id']!r}")
            print(f"    domain={item['domain']!r} sub_domain={item['sub_domain']!r}")
            print(f"    section={item['section_label']!r} chunk_order={item['chunk_order']!r} point_id={item['point_id']!r}")
            print(f"    excerpt={item['excerpt']!r}")

    print("\nCompleted. No Qdrant points, payloads, indexes, or PostgreSQL rows were modified.")
    try:
        from backend.app.core.db import close_pool
        close_pool()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
