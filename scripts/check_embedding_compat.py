"""Compare existing Qdrant passage vectors with the configured embedding provider."""
import argparse
import math
import os
import sys

from langchain_core.documents import Document
from qdrant_client import QdrantClient

from backend.app.core.config import get_settings
from backend.app.rag.vectorstore import EmbeddingProviderError, embed_documents
from backend.app.services.ingestion import build_qdrant_payload


DEFAULT_COLLECTION = "enterprise-it-support-kb-nemotron-embed-1b-v1"
_TEXT_SENTINEL = "__ayusaarthi_embedding_compat_text__"


def _stored_vector(vectors) -> list[float]:
    if isinstance(vectors, dict):
        if "default" in vectors:
            vectors = vectors["default"]
        elif len(vectors) == 1:
            vectors = next(iter(vectors.values()))
        else:
            raise ValueError("Point has multiple named vectors; cannot select a comparison vector.")
    if not isinstance(vectors, list) or not vectors:
        raise ValueError("Point does not contain a stored vector.")
    return [float(value) for value in vectors]


def _payload_text_field() -> str:
    payload = build_qdrant_payload(
        Document(page_content=_TEXT_SENTINEL),
        document_id="compat-check",
        chunk_order=0,
    )
    fields = [key for key, value in payload.items() if value == _TEXT_SENTINEL]
    if len(fields) != 1:
        raise RuntimeError("Could not identify the text field from the ingestion payload builder.")
    return fields[0]


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError(f"Vector dimension mismatch: stored={len(left)}, new={len(right)}.")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        raise ValueError("Cannot compare a zero-length vector.")
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("openrouter", "nvidia"))
    args = parser.parse_args()

    settings = get_settings()
    provider = args.provider or settings.embedding_provider
    key_name = "OPENROUTER_API_KEY" if provider == "openrouter" else "NVIDIA_API_KEY"
    key = settings.openrouter_api_key if provider == "openrouter" else settings.nvidia_api_key
    missing = [name for name, value in (
        (key_name, key),
        ("QDRANT_URL", settings.qdrant_url),
        ("QDRANT_API_KEY", settings.qdrant_api_key),
    ) if not value.strip()]
    if missing:
        print(f"Missing environment variable(s): {', '.join(missing)}", file=sys.stderr)
        return 2

    timeout = settings.embedding_api_timeout_seconds
    collection = (
        os.environ.get("QDRANT_COLLECTION_NAME")
        or settings.qdrant_collection_name
        or DEFAULT_COLLECTION
    )
    client = QdrantClient(
        url=settings.qdrant_url.strip(),
        api_key=settings.qdrant_api_key.strip(),
        timeout=timeout,
    )

    try:
        text_field = _payload_text_field()
        points, _ = client.scroll(
            collection_name=collection,
            limit=3,
            with_payload=[text_field],
            with_vectors=True,
        )
        if len(points) < 3:
            raise ValueError(f"Expected 3 Qdrant points, found {len(points)}.")

        passed = True
        for index, point in enumerate(points, start=1):
            payload = point.payload or {}
            text = payload.get(text_field)
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Point {point.id} has no non-empty text in payload field {text_field!r}.")
            stored = _stored_vector(point.vector)
            current = embed_documents([text], provider=provider)[0]
            similarity = _cosine_similarity(stored, current)
            point_passed = similarity >= 0.95
            passed = passed and point_passed
            print(
                f"Point {index} ({point.id}): cosine similarity={similarity:.6f} "
                f"{'PASS' if point_passed else 'FAIL'}"
            )

        print(
            "PASS: all sampled similarities are at least 0.95."
            if passed
            else "FAIL: one or more sampled similarities are below 0.95."
        )
        return 0 if passed else 1
    except (EmbeddingProviderError, OSError, TypeError, ValueError, RuntimeError) as exc:
        print(f"Embedding compatibility check could not complete: {exc}", file=sys.stderr)
        return 1
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
