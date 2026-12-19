"""Compare existing Qdrant passage vectors with NVIDIA Nemotron-3.5 embeddings."""
import json
import math
import os
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from qdrant_client import QdrantClient


MODEL = "nvidia/nemotron-3.5-embed-1b"
DEFAULT_COLLECTION = "enterprise-it-support-kb-nemotron-embed-1b-v1"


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


def _embed_passage(text: str, api_key: str, base_url: str, timeout: float) -> list[float]:
    request = Request(
        f"{base_url.rstrip('/')}/embeddings",
        data=json.dumps({
            "input": [text],
            "model": MODEL,
            "input_type": "passage",
            "truncate": "END",
            "encoding_format": "float",
        }).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        result = json.load(response)
    values = result["data"][0]["embedding"]
    if not isinstance(values, list) or not values:
        raise ValueError("NVIDIA returned an empty embedding.")
    return [float(value) for value in values]


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError(f"Vector dimension mismatch: stored={len(left)}, new={len(right)}.")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        raise ValueError("Cannot compare a zero-length vector.")
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def main() -> int:
    required = ("NVIDIA_API_KEY", "QDRANT_URL", "QDRANT_API_KEY")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        print(f"Missing environment variable(s): {', '.join(missing)}", file=sys.stderr)
        return 2

    timeout = float(os.environ.get("EMBEDDING_API_TIMEOUT_SECONDS", "90"))
    collection = os.environ.get("QDRANT_COLLECTION_NAME", DEFAULT_COLLECTION)
    client = QdrantClient(
        url=os.environ["QDRANT_URL"],
        api_key=os.environ["QDRANT_API_KEY"],
        timeout=timeout,
    )
    base_url = os.environ.get(
        "EMBEDDING_API_BASE_URL",
        "https://integrate.api.nvidia.com/v1",
    )

    try:
        points, _ = client.scroll(
            collection_name=collection,
            limit=3,
            with_payload=["chunk_text"],
            with_vectors=True,
        )
        if len(points) < 3:
            raise ValueError(f"Expected 3 Qdrant points, found {len(points)}.")

        passed = True
        for index, point in enumerate(points, start=1):
            payload = point.payload or {}
            chunk_text = payload.get("chunk_text")
            if not isinstance(chunk_text, str) or not chunk_text.strip():
                raise ValueError(f"Point {point.id} has no non-empty chunk_text.")
            stored = _stored_vector(point.vector)
            current = _embed_passage(chunk_text, os.environ["NVIDIA_API_KEY"], base_url, timeout)
            similarity = _cosine_similarity(stored, current)
            point_passed = similarity >= 0.95
            passed = passed and point_passed
            print(f"Point {index} ({point.id}): cosine similarity={similarity:.6f} "
                  f"{'PASS' if point_passed else 'FAIL'}")

        print("PASS: all sampled similarities are at least 0.95." if passed
              else "FAIL: one or more sampled similarities are below 0.95.")
        return 0 if passed else 1
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        if exc.code == 400 and "DEGRADED" in detail.upper():
            print("NVIDIA embedding endpoint is DEGRADED; compatibility check could not run.", file=sys.stderr)
        else:
            print(f"NVIDIA embedding request failed ({exc.code}): {detail}", file=sys.stderr)
        return 1
    except (URLError, TimeoutError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        print(f"Embedding compatibility check could not complete: {exc}", file=sys.stderr)
        return 1
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
