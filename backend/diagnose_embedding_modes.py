"""Read-only diagnostic: compare NVIDIA embedding input modes against existing Qdrant vectors.

Run from repository root:
    python -m backend.diagnose_embedding_modes
    python -m backend.diagnose_embedding_modes --query "What are the patent filing requirements in India?"

This script does NOT write, delete, or update Qdrant points and does NOT call ingestion.
It makes up to three small embedding API calls (query, passage probe, and legacy-no-mode)
for the same question, then runs read-only Qdrant searches so results can be compared.
The `passage` run is diagnostic only; it is not a recommendation to use passage mode for
production query embeddings. NVIDIA documents `query` for user queries and `passage` for
indexed document text.
"""
from __future__ import annotations

import argparse
import json
import logging
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from qdrant_client import QdrantClient
from backend.app.core.config import get_settings


def embed(text: str, mode: str | None) -> tuple[list[float] | None, str | None]:
    settings = get_settings()
    api_key = getattr(settings, "nvidia_api_key", "")
    if not api_key:
        return None, "NVIDIA_API_KEY is missing"
    base_url = settings.embedding_api_base_url.rstrip("/")
    payload = {
        "input": [text],
        "model": settings.embedding_api_model,
        "encoding_format": "float",
    }
    if mode is not None:
        payload["input_type"] = mode
    request = Request(
        f"{base_url}/embeddings",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=settings.embedding_api_timeout_seconds) as response:
            result = json.load(response)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        return None, f"HTTP {exc.code}: {detail}"
    except (URLError, TimeoutError) as exc:
        return None, f"request failed: {exc}"
    data = result.get("data")
    if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0].get("embedding"), list):
        return None, "unexpected embedding API response"
    vector = [float(x) for x in data[0]["embedding"]]
    if len(vector) != settings.embedding_dimension:
        return None, f"dimension mismatch: received {len(vector)}, expected {settings.embedding_dimension}"
    return vector, None


def search(mode_label: str, vector: list[float], limit: int) -> None:
    settings = get_settings()
    client = QdrantClient(
        url=settings.qdrant_url.strip(),
        api_key=settings.qdrant_api_key.strip() or None,
        timeout=60,
    )
    collection = settings.qdrant_collection_name
    print(f"\n{'=' * 90}\nMODE={mode_label} COLLECTION={collection} LIMIT={limit}")
    results = client.query_points(
        collection_name=collection,
        query=vector,
        limit=limit,
        with_payload=True,
        with_vectors=False,
    )
    for rank, point in enumerate(results.points, start=1):
        payload = point.payload or {}
        source = next((payload.get(k) for k in ("filename", "file_name", "source", "document_name", "title") if payload.get(k)), "")
        excerpt = str(payload.get("chunk_text") or payload.get("page_content") or "").replace("\n", " ")
        print(
            f"rank={rank} score={point.score:.6f} source={source!r} "
            f"document_id={payload.get('document_id')!r} domain={payload.get('domain')!r} "
            f"sub_domain={payload.get('sub_domain')!r} section={payload.get('section_label')!r} "
            f"chunk_order={payload.get('chunk_order')!r}\n  excerpt={excerpt[:280]!r}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--query",
        default="What are the statutory rules and restrictions for advertising AYUSH formulations?",
        help="Question text used for read-only comparison",
    )
    parser.add_argument("--limit", type=int, default=10, help="Number of Qdrant results per mode (default: 10)")
    parser.add_argument("--skip-legacy", action="store_true", help="Skip the request without input_type")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    settings = get_settings()
    if not settings.qdrant_url:
        raise SystemExit("QDRANT_URL is missing")
    if not settings.embedding_api_base_url or not settings.embedding_api_model:
        raise SystemExit("Embedding API URL/model setting is missing")

    print(f"Question: {args.query}")
    print(f"Model: {settings.embedding_api_model}; expected dimension: {settings.embedding_dimension}")
    modes: list[tuple[str, str | None]] = [("query", "query"), ("passage_probe_only", "passage")]
    if not args.skip_legacy:
        modes.append(("legacy_without_input_type", None))

    successes = 0
    for label, mode in modes:
        vector, error = embed(args.query, mode)
        if error:
            print(f"\nMODE={label} EMBEDDING_FAILED: {error}")
            continue
        assert vector is not None
        search(label, vector, max(1, min(args.limit, 20)))
        successes += 1
    print("\nRead-only diagnostic complete. No Qdrant points were modified.")
    print("Compare whether any mode retrieves the expected legislation/advertising document rather than pharmacopoeia ingredient chunks.")
    return 0 if successes else 1


if __name__ == "__main__":
    raise SystemExit(main())
