"""Qdrant vector store with compatible remote embedding providers."""
import logging
import json
import math
import re
import time
import urllib.error
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import uuid
from typing import Optional

from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from backend.app.core.config import get_settings
from backend.app.services.ingestion import build_qdrant_payload

logger = logging.getLogger(__name__)
settings = get_settings()
_qdrant_client: Optional[QdrantClient] = None


class EmbeddingProviderError(RuntimeError):
    """Raised when the primary and optional fallback embedding providers fail."""


def _provider_config(provider: str) -> tuple[str, str, dict[str, str]]:
    if provider == "openrouter":
        if not settings.openrouter_api_key.strip():
            raise EmbeddingProviderError("OPENROUTER_API_KEY is missing")
        headers = {}
        if settings.openrouter_site_url.strip():
            headers["HTTP-Referer"] = settings.openrouter_site_url.strip()
        if settings.openrouter_app_name.strip():
            headers["X-Title"] = settings.openrouter_app_name.strip()
        return (
            f"{settings.openrouter_base_url.rstrip('/')}/embeddings",
            settings.openrouter_api_key.strip(),
            headers,
        )
    if provider == "nvidia":
        if not settings.nvidia_api_key.strip():
            raise EmbeddingProviderError("NVIDIA_API_KEY is missing")
        return (
            f"{settings.embedding_api_base_url.rstrip('/')}/embeddings",
            settings.nvidia_api_key.strip(),
            {},
        )
    raise ValueError(f"Unknown embedding provider: {provider}")


def _provider_model(provider: str) -> str:
    model = (
        settings.openrouter_embedding_model
        if provider == "openrouter"
        else settings.embedding_api_model
    ).strip()
    if not model or any(character.isspace() for character in model):
        variable = (
            "OPENROUTER_EMBEDDING_MODEL"
            if provider == "openrouter"
            else "EMBEDDING_API_MODEL"
        )
        raise RuntimeError(f"{variable} must be a model ID, not a display name.")
    if model != "nvidia/nemotron-3.5-embed-1b":
        if provider == "openrouter" and model.lower().endswith(":free"):
            raise RuntimeError(
                "OPENROUTER_EMBEDDING_MODEL must not end in ':free'; the free "
                "variant is NVIDIA-hosted and may be unreliable."
            )
        variable = (
            "OPENROUTER_EMBEDDING_MODEL"
            if provider == "openrouter"
            else "EMBEDDING_API_MODEL"
        )
        raise RuntimeError(
            f"{variable} must remain 'nvidia/nemotron-3.5-embed-1b' "
            "to preserve the Qdrant vector space."
        )
    return model


def _parse_embeddings(result: object, provider: str, expected_count: int) -> list[list[float]]:
    data = result.get("data") if isinstance(result, dict) else None
    if not isinstance(data, list) or len(data) != expected_count:
        raise RuntimeError(f"{provider} returned malformed or incomplete embedding data")

    indexed_vectors: list[tuple[int, list[float]]] = []
    seen_indexes: set[int] = set()
    for item in data:
        if not isinstance(item, dict):
            raise RuntimeError(f"{provider} returned malformed embedding data")
        index = item.get("index")
        values = item.get("embedding")
        if (
            not isinstance(index, int)
            or isinstance(index, bool)
            or index < 0
            or index >= expected_count
            or index in seen_indexes
            or not isinstance(values, list)
            or not values
            or any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in values)
        ):
            raise RuntimeError(f"{provider} returned malformed embedding data")
        vector = [float(value) for value in values]
        if len(vector) != settings.embedding_dimension:
            raise RuntimeError(
                f"{provider} returned dimension {len(vector)}, expected "
                f"{settings.embedding_dimension}; do not change the Qdrant collection."
            )
        if any(not math.isfinite(value) for value in vector):
            raise RuntimeError(f"{provider} returned a non-finite embedding value")
        seen_indexes.add(index)
        indexed_vectors.append((index, vector))

    if len(seen_indexes) != expected_count:
        raise RuntimeError(f"{provider} returned malformed embedding indexes")
    return [vector for _index, vector in sorted(indexed_vectors)]


def _post_embeddings(
    provider: str,
    texts: list[str],
    input_type: str,
    timeout: float,
) -> list[list[float]]:
    url, api_key, optional_headers = _provider_config(provider)
    if input_type not in {"query", "passage"}:
        raise ValueError("input_type must be 'query' or 'passage'")

    payload = {
        "input": texts,
        "model": _provider_model(provider),
        "encoding_format": "float",
    }
    if provider == "nvidia":
        payload.update({"input_type": input_type, "truncate": "END"})
    elif settings.openrouter_send_input_type:
        # NVIDIA's model contract uses query/passage; see its NIM API reference.
        payload["input_type"] = input_type

    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            **optional_headers,
        },
        method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        return _parse_embeddings(json.load(response), provider, len(texts))


def _redact_provider_keys(message: str) -> str:
    for key in (settings.nvidia_api_key, settings.openrouter_api_key):
        if key:
            message = message.replace(key, "[REDACTED]")
    return message


def _request_with_retries(provider: str, texts: list[str], input_type: str) -> list[list[float]]:
    try:
        _url, _api_key, _headers = _provider_config(provider)
    except EmbeddingProviderError:
        raise

    deadline = time.monotonic() + settings.embedding_api_timeout_seconds
    last_error: Exception | None = None
    for attempt in range(3):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            return _post_embeddings(provider, texts, input_type, remaining)
        except HTTPError as exc:
            detail = _redact_provider_keys(exc.read().decode("utf-8", errors="replace"))
            if provider == "openrouter" and exc.code == 400 and "input_type" in detail.lower():
                logger.warning(
                    "OpenRouter rejected input_type; set OPENROUTER_SEND_INPUT_TYPE=false."
                )
            retryable = exc.code == 429 or 500 <= exc.code <= 599 or (
                exc.code == 400 and "DEGRADED" in detail.upper()
            )
            last_error = RuntimeError(f"{provider} embedding request failed ({exc.code}): {detail}")
            if not retryable:
                break
        except (URLError, TimeoutError, urllib.error.ContentTooShortError) as exc:
            last_error = RuntimeError(
                f"{provider} embedding request failed: "
                f"{_redact_provider_keys(str(exc))}"
            )
        except (RuntimeError, ValueError, json.JSONDecodeError) as exc:
            last_error = RuntimeError(_redact_provider_keys(str(exc)))
            break

        if attempt < 2:
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(min(0.5 * (2**attempt), remaining))

    raise EmbeddingProviderError(
        f"{provider} embeddings failed: "
        f"{_redact_provider_keys(str(last_error or TimeoutError('request timed out')))}"
    ) from last_error


def _embed_with_provider(
    texts: list[str], input_type: str, provider: str | None = None
) -> list[list[float]]:
    primary = (provider or settings.embedding_provider).strip().lower()
    fallback = (
        settings.embedding_fallback_provider.strip().lower()
        if provider is None
        else ""
    )
    try:
        vectors = _request_with_retries(primary, texts, input_type)
        logger.info("Embedding provider served request: %s", primary)
        return vectors
    except EmbeddingProviderError as primary_error:
        if not fallback or fallback == primary:
            raise
        try:
            vectors = _request_with_retries(fallback, texts, input_type)
            logger.info("Embedding provider served request: %s", fallback)
            return vectors
        except EmbeddingProviderError as fallback_error:
            raise EmbeddingProviderError(
                f"{primary} embeddings failed ({primary_error}); "
                f"{fallback} fallback failed ({fallback_error})"
            ) from fallback_error


def get_embedding_model_name(provider: str | None = None) -> str:
    """Return the effective model ID without exposing provider credentials."""
    return _provider_model((provider or settings.embedding_provider).strip().lower())


def _qdrant_url() -> str:
    """Return the Qdrant endpoint without whitespace copied from a secret store."""
    url = settings.qdrant_url.strip()
    if not url:
        raise RuntimeError("QDRANT_URL is not configured")
    return url


def _qdrant_api_key() -> str | None:
    key = settings.qdrant_api_key.strip()
    return key or None


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if not norm:
        raise RuntimeError("The embedding provider returned a zero-length vector")
    return [float(value / norm) for value in vector]


def embed_documents(
    texts: list[str], *, provider: str | None = None
) -> list[list[float]]:
    """Embed indexed passages in batches and normalize vectors for Qdrant."""
    if not texts:
        return []

    batch_size = max(1, settings.embedding_batch_size)
    all_embeddings: list[list[float]] = []
    total_batches = (len(texts) + batch_size - 1) // batch_size

    for batch_number, start in enumerate(range(0, len(texts), batch_size), start=1):
        batch = texts[start : start + batch_size]
        for vector in _embed_with_provider(
            batch, settings.embedding_document_input_type, provider
        ):
            all_embeddings.append(_normalize(vector))
        logger.info(
            "Embedded remote batch %d/%d (%d/%d texts)",
            batch_number,
            total_batches,
            min(start + len(batch), len(texts)),
            len(texts),
        )

    return all_embeddings


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Backward-compatible alias for document embedding."""
    return embed_documents(texts)


def embed_query(text: str, *, provider: str | None = None) -> list[float]:
    """Embed a retrieval query using the selected provider's query mode."""
    if not text or not text.strip():
        raise ValueError("Query text cannot be empty")
    vectors = _embed_with_provider([text], "query", provider)
    if len(vectors) != 1:
        raise RuntimeError("Embedding provider returned an unexpected number of query embeddings")
    return _normalize(vectors[0])


_RETRIEVAL_STOP_WORDS = {
    "about", "after", "also", "and", "are", "been", "being", "can", "does",
    "for", "from", "have", "into", "that", "the", "their", "this", "what",
    "when", "where", "which", "with", "your", "you", "under", "between",
}

# Small query-time synonym groups. These are used only to re-rank existing
# Qdrant candidates; they do not change document text, embeddings, or storage.
_RETRIEVAL_CONCEPTS = {
    # These must be genuinely advertising-related. Generic words such as
    # "therapeutic" or "claim" alone are common in AYUSH ingredient monographs
    # and must not make an unrelated chunk appear relevant to advertising rules.
    "advertising": {
        "advertis", "advertisement", "advertisements", "misleading",
        "objectionable", "endorsement", "endorsements", "publicity",
    },
    "patent": {"patent", "patents", "patentability", "invention", "inventive", "priorart"},
    "trademark": {"trademark", "trademarks", "brand", "branding", "logo", "mark"},
    "geographical_indication": {"geographical", "geographic", "indication", "indications", "gi"},
    "copyright": {"copyright", "copyrights", "author", "authorship", "creative", "work"},
    "traditional_knowledge": {"traditional", "knowledge", "tkdl", "indigenous", "folklore"},
    "ayush": {"ayush", "ayurveda", "siddha", "unani", "homoeopathy", "homeopathy", "formulation", "formulations"},
}

def _tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(token) >= 3}

def _group_present(text: str, aliases: set[str]) -> bool:
    words = _tokens(text)
    for alias in aliases:
        # Prefix matching covers simple variants such as advertise/advertising.
        if any(word == alias or (len(alias) >= 5 and word.startswith(alias[:5])) for word in words):
            return True
    # Preserve important multi-word/topic phrase matches after tokenization.
    lowered = (text or "").lower()
    if "geographical_indication" in aliases and ("geographical indication" in lowered or "geographic indication" in lowered):
        return True
    if "priorart" in aliases and "prior art" in lowered:
        return True
    return False

def _advertising_specific_signal(text: str) -> bool:
    """Detect actual ad/regulatory language, not general AYUSH therapeutic text."""
    lowered = (text or "").lower()
    words = _tokens(lowered)

    # An explicit advertise/advertisement word is the strongest signal.
    if any(word.startswith("advertis") for word in words):
        return True

    product_context = {
        "drug", "drugs", "medicine", "medicines", "product", "products",
        "formulation", "formulations", "ayush", "herbal", "preparation",
    }
    if "misleading" in words and words & product_context:
        return True
    if words & {"endorsement", "endorsements", "endorsing", "endorsed"} and words & product_context:
        return True
    if "publicity" in words and words & product_context:
        return True
    if words & {"promotional", "promotion", "promote", "promoting"} and words & {
        "advertisement", "advertising", "material", "claim", "claims", "drug", "drugs", "product", "products"
    }:
        return True
    return False


def _specific_topic_signal(text: str, topic: str) -> bool:
    if topic == "advertising":
        return _advertising_specific_signal(text)
    return _group_present(text, _RETRIEVAL_CONCEPTS.get(topic, set()))


def _query_topics(query: str) -> set[str]:
    return {name for name, aliases in _RETRIEVAL_CONCEPTS.items() if _group_present(query, aliases)}


def _rerank_candidates(query: str, docs: list[Document]) -> list[Document]:
    """Rerank dense candidates without rewarding generic topic vocabulary as proof."""
    if not docs:
        return docs
    query_words = _tokens(query) - _RETRIEVAL_STOP_WORDS
    active_topics = _query_topics(query)
    core_topics = active_topics & {
        "advertising", "patent", "trademark", "geographical_indication",
        "copyright", "traditional_knowledge",
    }
    ranked: list[tuple[float, Document]] = []
    for original_rank, doc in enumerate(docs, start=1):
        text = doc.page_content or ""
        content_words = _tokens(text)
        direct_matches = sum(
            1 for word in query_words
            if any(candidate == word or (len(word) >= 5 and candidate.startswith(word[:5]))
                   for candidate in content_words)
        )
        direct_score = direct_matches / max(1, len(query_words))
        topic_matches = {topic for topic in core_topics if _specific_topic_signal(text, topic)}
        topic_score = len(topic_matches) / max(1, len(core_topics))
        rank_score = 1.0 - ((original_rank - 1) / max(1, len(docs) - 1))

        # For specific legal-topic questions, candidates without a signal in the
        # actual chunk receive only a small tie-break score. AYUSH/therapeutic words
        # alone cannot beat evidence explicitly about advertisements or restrictions.
        if core_topics and topic_score == 0:
            rerank_score = 0.08 * direct_score + 0.02 * rank_score
        elif core_topics:
            rerank_score = 0.60 * topic_score + 0.27 * direct_score + 0.13 * rank_score
        else:
            rerank_score = 0.65 * direct_score + 0.35 * rank_score

        doc.metadata["_qdrant_rank"] = original_rank
        doc.metadata["_rerank_score"] = round(rerank_score, 6)
        doc.metadata["_topic_match_score"] = round(topic_score, 6)
        doc.metadata["_specific_topic_match"] = bool(topic_matches) if core_topics else False
        doc.metadata["_lexical_match_score"] = round(direct_score, 6)
        ranked.append((rerank_score, doc))

    ranked.sort(key=lambda item: item[0], reverse=True)
    # First prefer candidates with a strict topic signal. Apply document diversity
    # only when multiple distinct source documents contain such a signal, so useful
    # adjacent chunks from a single relevant statute are not unnecessarily removed.
    specific_docs = {
        str(doc.metadata.get("document_id") or doc.metadata.get("filename") or doc.metadata.get("source") or "")
        for _, doc in ranked if doc.metadata.get("_specific_topic_match")
    }
    diverse_limit = max(1, int(getattr(settings, "rag_max_chunks_per_document", 3)))
    selected: list[Document] = []
    seen_text: set[str] = set()
    per_document: dict[str, int] = {}
    for _score, doc in ranked:
        normalized = " ".join((doc.page_content or "").lower().split())
        if not normalized or normalized in seen_text:
            continue
        doc_id = str(doc.metadata.get("document_id") or doc.metadata.get("filename") or doc.metadata.get("source") or "unknown")
        if len(specific_docs) > 1 and doc.metadata.get("_specific_topic_match"):
            if per_document.get(doc_id, 0) >= diverse_limit:
                continue
            per_document[doc_id] = per_document.get(doc_id, 0) + 1
        seen_text.add(normalized)
        selected.append(doc)
    return selected


def get_qdrant_client() -> QdrantClient:
    """Lazy-load the Qdrant client."""
    global _qdrant_client
    if _qdrant_client is None:
        _qdrant_client = QdrantClient(
            url=_qdrant_url(),
            api_key=_qdrant_api_key(),
            timeout=60,
        )
        logger.info("Qdrant client initialized")
    return _qdrant_client


_collection_ensured = False


def ensure_collection() -> None:
    """Create the configured collection if absent; never delete/recreate a collection."""
    global _collection_ensured
    if _collection_ensured:
        return
    client = get_qdrant_client()
    collection_name = settings.qdrant_collection_name
    desired_dim = settings.embedding_dimension
    exists = False
    try:
        exists = client.collection_exists(collection_name)
    except Exception:
        try:
            client.get_collection(collection_name)
            exists = True
        except Exception:
            exists = False

    if exists:
        info = client.get_collection(collection_name)
        vec_cfg = info.config.params.vectors
        if isinstance(vec_cfg, dict):
            vector_configs = list(vec_cfg.items())
            if not vector_configs:
                raise RuntimeError(f"Collection '{collection_name}' has no vector configuration")
            for vname, vparams in vector_configs:
                if vparams.size != desired_dim:
                    raise RuntimeError(
                        f"Collection '{collection_name}' vector '{vname}' has dimension "
                        f"{vparams.size}, expected {desired_dim}."
                    )
                if vparams.distance != qmodels.Distance.COSINE:
                    raise RuntimeError(
                        f"Collection '{collection_name}' vector '{vname}' uses {vparams.distance}; expected Cosine."
                    )
                logger.info("Validated Qdrant collection '%s' vector '%s' (%d dimensions)", collection_name, vname, vparams.size)
                break
        elif vec_cfg.size != desired_dim:
            raise RuntimeError(
                f"Collection '{collection_name}' has dimension {vec_cfg.size}, expected {desired_dim}."
            )
        elif vec_cfg.distance != qmodels.Distance.COSINE:
            raise RuntimeError(
                f"Collection '{collection_name}' uses {vec_cfg.distance}; expected Cosine distance."
            )
    else:
        logger.info("Creating Qdrant collection '%s' (%d-dimensional cosine vectors)", collection_name, desired_dim)
        client.create_collection(
            collection_name=collection_name,
            vectors_config=qmodels.VectorParams(size=desired_dim, distance=qmodels.Distance.COSINE),
        )

    try:
        col_info = client.get_collection(collection_name)
        existing_indexes = set(col_info.payload_schema.keys()) if col_info.payload_schema else set()
        for field in ("document_id", "domain", "sub_domain"):
            if field not in existing_indexes:
                client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field,
                    field_schema=qmodels.PayloadSchemaType.KEYWORD,
                    wait=True,
                )
    except Exception as exc:
        raise RuntimeError(f"Unable to validate payload indexes for '{collection_name}'") from exc
    _collection_ensured = True


def add_documents(chunks: list[Document]) -> list[str]:
    """Embed and upsert a list of LangChain documents into Qdrant."""
    if not chunks:
        return []
    ensure_collection()
    client = get_qdrant_client()
    collection = settings.qdrant_collection_name
    vectors = embed_documents([chunk.page_content for chunk in chunks])
    points = []
    point_ids = []
    for order, (chunk, vector) in enumerate(zip(chunks, vectors), start=1):
        point_id = str(uuid.uuid4())
        point_ids.append(point_id)
        payload = build_qdrant_payload(
            chunk,
            document_id=str(chunk.metadata.get("document_id") or chunk.metadata.get("source", "")),
            chunk_order=order,
            folder_path=str(chunk.metadata.get("folder_path", "")),
            domain=chunk.metadata.get("domain"),
            sub_domain=chunk.metadata.get("sub_domain"),
            chunk_type=str(chunk.metadata.get("chunk_type") or "fallback_fixed"),
            content_hash=str(chunk.metadata.get("content_hash") or ""),
        )
        points.append(qmodels.PointStruct(id=point_id, vector=vector, payload=payload))
    for start in range(0, len(points), 100):
        client.upsert(collection_name=collection, points=points[start : start + 100], wait=True)
    logger.info("Upserted %d points into '%s'", len(points), collection)
    return point_ids


def upsert_points(point_ids: list[str], vectors: list[list[float]], payloads: list[dict]) -> None:
    """Upsert points with caller-provided deterministic IDs and payloads."""
    if not (len(point_ids) == len(vectors) == len(payloads)):
        raise ValueError("point_ids, vectors and payloads must have equal lengths")
    ensure_collection()
    client = get_qdrant_client()
    points = [
        qmodels.PointStruct(id=pid, vector=vec, payload=payload)
        for pid, vec, payload in zip(point_ids, vectors, payloads)
    ]
    for start in range(0, len(points), 100):
        client.upsert(collection_name=settings.qdrant_collection_name, points=points[start : start + 100], wait=True)


def delete_points(point_ids: list[str]) -> None:
    if not point_ids:
        return
    client = get_qdrant_client()
    client.delete(
        collection_name=settings.qdrant_collection_name,
        points_selector=qmodels.PointIdsList(points=point_ids),
        wait=True,
    )


def points_exist(point_ids: list[str]) -> set[str]:
    """Return the subset of point IDs that actually exist in Qdrant."""
    if not point_ids:
        return set()
    ensure_collection()
    client = get_qdrant_client()
    existing: set[str] = set()
    for start in range(0, len(point_ids), 100):
        batch = point_ids[start : start + 100]
        results = client.retrieve(
            collection_name=settings.qdrant_collection_name,
            ids=batch,
            with_payload=False,
            with_vectors=False,
        )
        existing.update(str(point.id) for point in results)
    return existing


def delete_points_by_file_id(file_id: str) -> int:
    """Delete all points whose payload identifies this Drive document."""
    ensure_collection()
    client = get_qdrant_client()
    count = file_has_chunks(file_id)
    client.delete(
        collection_name=settings.qdrant_collection_name,
        points_selector=qmodels.FilterSelector(
            filter=qmodels.Filter(
                must=[qmodels.FieldCondition(key="document_id", match=qmodels.MatchValue(value=file_id))]
            )
        ),
        wait=True,
    )
    return count


def file_has_chunks(file_id: str) -> int:
    """Return the number of points for this Drive document."""
    ensure_collection()
    client = get_qdrant_client()
    count = client.count(
        collection_name=settings.qdrant_collection_name,
        count_filter=qmodels.Filter(
            must=[qmodels.FieldCondition(key="document_id", match=qmodels.MatchValue(value=file_id))]
        ),
        exact=True,
    )
    return int(count.count)


def get_file_points(file_id: str) -> list[dict]:
    """Return all Qdrant point IDs and payloads belonging to a Drive file."""
    ensure_collection()
    client = get_qdrant_client()
    points: list[dict] = []
    offset = None
    while True:
        results, offset = client.scroll(
            collection_name=settings.qdrant_collection_name,
            scroll_filter=qmodels.Filter(
                must=[qmodels.FieldCondition(key="document_id", match=qmodels.MatchValue(value=file_id))]
            ),
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        points.extend(
            {"point_id": str(point.id), "payload": dict(point.payload or {})}
            for point in results
        )
        if offset is None or not results:
            break
    return points


def _ensure_full_text_payload_index(client: QdrantClient) -> None:
    """Create a full-text index over existing payload text only when retrieval needs it."""
    collection_name = settings.qdrant_collection_name
    info = client.get_collection(collection_name)
    payload_schema = info.payload_schema or {}
    if "chunk_text" in payload_schema:
        return
    logger.info(
        "Creating Qdrant full-text payload index on existing 'chunk_text' field; "
        "this affects collection indexing only, not stored points"
    )
    client.create_payload_index(
        collection_name=collection_name,
        field_name="chunk_text",
        field_schema=qmodels.PayloadSchemaType.TEXT,
        wait=True,
    )


_LEXICAL_EXPANSIONS = {
    "advertising": [
        "rule 170",
        "magic remedies",
        "objectionable advertisement",
        "objectionable advertisements",
        "misleading advertisement",
        "misleading advertisements",
        "advertisement of drugs",
        "advertisements of ayurvedic",
        "prohibition of advertisements",
    ],
    "patent": [
        "patent application",
        "patents rules",
        "complete specification",
        "provisional specification",
        "inventive step",
        "form 1",
    ],
    "trademark": [
        "trademark registration",
        "trade marks act",
        "trademarks act",
        "opposition to registration",
    ],
    "geographical_indication": [
        "geographical indication",
        "registration of geographical indications",
        "geographical indications act",
    ],
    "copyright": [
        "copyright act",
        "copyright registration",
        "copyright infringement",
    ],
    "traditional_knowledge": [
        "traditional knowledge",
        "traditional knowledge digital library",
        "defensive protection",
        "biopiracy",
    ],
}


def _lexical_terms_for_query(query: str) -> list[str]:
    """Expand common IPR question wording to legal terms found in source chunks."""
    topics = _query_topics(query)
    terms: list[str] = []
    for topic in (
        "advertising", "patent", "trademark", "geographical_indication",
        "copyright", "traditional_knowledge",
    ):
        if topic in topics:
            terms.extend(_LEXICAL_EXPANSIONS.get(topic, []))
    # Include meaningful words from the user's own query last. Specific legal
    # phrases run first so broad words like 'AYUSH' cannot crowd out legal text.
    query_tokens = sorted(
        (token for token in _tokens(query) if len(token) >= 5 and token not in _RETRIEVAL_STOP_WORDS),
        key=lambda token: (-len(token), token),
    )
    terms.extend(query_tokens[:5])
    deduplicated: list[str] = []
    seen: set[str] = set()
    for term in terms:
        normalized = " ".join(term.lower().split())
        if normalized and normalized not in seen:
            seen.add(normalized)
            deduplicated.append(normalized)
    return deduplicated


def _lexical_search_candidates(query: str, client: QdrantClient) -> list[Document]:
    """Fetch existing text-payload matches as lexical candidates; does not write points."""
    if not getattr(settings, "rag_lexical_search_enabled", True):
        return []

    terms = _lexical_terms_for_query(query)
    if not terms:
        return []
    # Index creation is deliberately triggered only by query-time lexical search,
    # not by the shared ensure_collection() function used by ingestion.
    _ensure_full_text_payload_index(client)
    per_term_limit = max(1, int(getattr(settings, "rag_lexical_per_term_k", 25)))
    max_candidates = max(1, int(getattr(settings, "rag_lexical_max_candidates", 200)))
    candidates: dict[str, Document] = {}
    for term in terms:
        remaining = max_candidates - len(candidates)
        if remaining <= 0:
            break
        try:
            points, _next_offset = client.scroll(
                collection_name=settings.qdrant_collection_name,
                scroll_filter=qmodels.Filter(
                    must=[
                        qmodels.FieldCondition(
                            key="chunk_text",
                            match=qmodels.MatchText(text=term),
                        )
                    ]
                ),
                limit=min(per_term_limit, remaining),
                with_payload=True,
                with_vectors=False,
            )
        except Exception:
            logger.exception("Qdrant lexical retrieval failed for term=%r", term)
            continue

        for point in points:
            point_id = str(point.id)
            payload = dict(point.payload or {})
            text = payload.get("chunk_text") or ""
            if not text:
                continue
            existing = candidates.get(point_id)
            if existing is not None:
                matched = list(existing.metadata.get("_lexical_matched_terms", []))
                if term not in matched:
                    matched.append(term)
                existing.metadata["_lexical_matched_terms"] = matched
                continue
            payload["_score"] = None  # lexical-only candidate has no dense similarity score
            payload["_retrieval_origin"] = "lexical"
            payload["_lexical_matched_terms"] = [term]
            payload["_qdrant_point_id"] = point_id
            candidates[point_id] = Document(page_content=text, metadata=payload)

    lexical_docs = list(candidates.values())
    if getattr(settings, "rag_retrieval_debug", False):
        logger.info(
            "RAG_LEXICAL_RETRIEVAL terms=%r unique_candidates=%d limit_per_term=%d",
            terms,
            len(lexical_docs),
            per_term_limit,
        )
        excerpt_chars = max(80, int(getattr(settings, "rag_retrieval_excerpt_chars", 320)))
        for rank, doc in enumerate(lexical_docs, start=1):
            meta = doc.metadata
            excerpt = " ".join(doc.page_content.split())[:excerpt_chars]
            logger.info(
                "RAG_LEXICAL_CANDIDATE rank=%d terms=%r point_id=%r source=%r domain=%r "
                "sub_domain=%r section=%r excerpt=%r",
                rank,
                meta.get("_lexical_matched_terms", []),
                meta.get("_qdrant_point_id"),
                meta.get("filename") or meta.get("source") or meta.get("document_name"),
                meta.get("domain", ""),
                meta.get("sub_domain", ""),
                meta.get("section_label", meta.get("section", "")),
                excerpt,
            )
    return lexical_docs


def _merge_candidates(dense_docs: list[Document], lexical_docs: list[Document]) -> list[Document]:
    """Merge semantic and lexical hits while preserving dense scores for duplicates."""
    merged: dict[str, Document] = {}
    order: list[str] = []

    for rank, doc in enumerate(dense_docs, start=1):
        point_id = str(doc.metadata.get("_qdrant_point_id") or doc.metadata.get("point_id") or "")
        if not point_id:
            point_id = f"dense:{rank}:{hash((doc.page_content or '')[:120])}"
        doc.metadata["_retrieval_origin"] = "dense"
        doc.metadata["_qdrant_rank"] = rank
        if point_id not in merged:
            merged[point_id] = doc
            order.append(point_id)

    for doc in lexical_docs:
        point_id = str(doc.metadata.get("_qdrant_point_id") or "")
        if not point_id:
            point_id = f"lexical:{hash((doc.page_content or '')[:120])}"
        if point_id in merged:
            current = merged[point_id]
            current.metadata["_retrieval_origin"] = "dense+lexical"
            current_terms = list(current.metadata.get("_lexical_matched_terms", []))
            for term in doc.metadata.get("_lexical_matched_terms", []):
                if term not in current_terms:
                    current_terms.append(term)
            current.metadata["_lexical_matched_terms"] = current_terms
        else:
            doc.metadata["_qdrant_rank"] = len(order) + 1
            merged[point_id] = doc
            order.append(point_id)
    return [merged[point_id] for point_id in order]


class QdrantRetriever:
    """Minimal retriever compatible with the existing RAG workflow's .invoke() call."""

    def __init__(self, top_k: int | None = None):
        self.top_k = top_k or settings.top_k

    def invoke(self, query: str) -> list[Document]:
        ensure_collection()
        client = get_qdrant_client()
        debug = getattr(settings, "rag_retrieval_debug", False)
        started = time.perf_counter()
        if debug:
            # Intentionally opt-in: this may log part of a user query to local/server logs.
            logger.info(
                "RAG_RETRIEVAL_START collection=%s model=%s dimension=%s top_k=%s query=%r",
                settings.qdrant_collection_name,
                settings.embedding_api_model,
                settings.embedding_dimension,
                self.top_k,
                query[:500],
            )
        embedding_started = time.perf_counter()
        query_vector = embed_query(query)
        embedding_seconds = time.perf_counter() - embedding_started
        qdrant_started = time.perf_counter()
        candidate_k = max(
            self.top_k,
            int(getattr(settings, "rag_candidate_k", 32)),
            self.top_k * 4,
        )
        results = client.query_points(
            collection_name=settings.qdrant_collection_name,
            query=query_vector,
            limit=candidate_k,
            with_payload=True,
            with_vectors=False,
        )
        qdrant_seconds = time.perf_counter() - qdrant_started
        docs: list[Document] = []
        missing_text_count = 0
        for point in results.points:
            payload = dict(point.payload or {})
            payload["_score"] = point.score
            payload["_retrieval_origin"] = "dense"
            payload["_qdrant_point_id"] = str(point.id)
            content = payload.get("chunk_text") or ""
            if content:
                docs.append(Document(page_content=content, metadata=payload))
            else:
                missing_text_count += 1
        if debug:
            for candidate_rank, candidate in enumerate(docs, start=1):
                meta = candidate.metadata
                excerpt_chars = max(80, int(getattr(settings, "rag_retrieval_excerpt_chars", 320)))
                excerpt = " ".join(candidate.page_content.split())[:excerpt_chars]
                logger.info(
                    "RAG_DENSE_CANDIDATE rank=%d qdrant_score=%s document_id=%r domain=%r sub_domain=%r section=%r chunk_order=%r excerpt=%r",
                    candidate_rank, meta.get("_score"), meta.get("document_id"),
                    meta.get("domain", ""), meta.get("sub_domain", ""),
                    meta.get("section_label", meta.get("section", "")),
                    meta.get("chunk_order", meta.get("chunk_index", "")), excerpt,
                )
        lexical_started = time.perf_counter()
        lexical_docs = _lexical_search_candidates(query, client)
        lexical_seconds = time.perf_counter() - lexical_started
        merged_docs = _merge_candidates(docs, lexical_docs)
        if debug:
            logger.info(
                "RAG_HYBRID_RETRIEVAL dense_candidates=%d lexical_candidates=%d merged_candidates=%d lexical_seconds=%.3f",
                len(docs), len(lexical_docs), len(merged_docs), lexical_seconds,
            )
        reranked = _rerank_candidates(query, merged_docs)
        selected = reranked[: self.top_k]
        if debug:
            logger.info(
                "RAG_RETRIEVAL_DONE candidates=%d returned_points=%d usable_chunks=%d "
                "missing_chunk_text=%d selected_after_rerank=%d embedding_seconds=%.3f "
                "qdrant_seconds=%.3f total_seconds=%.3f",
                len(results.points), len(results.points), len(merged_docs), missing_text_count,
                len(selected), embedding_seconds, qdrant_seconds, time.perf_counter() - started,
            )
            for rank, doc in enumerate(selected, start=1):
                logger.info(
                    "RAG_RERANKED_CHUNK rank=%d qdrant_rank=%s retrieval_origin=%s lexical_terms=%r qdrant_score=%s "
                    "rerank_score=%s topic_score=%s strict_topic_match=%s lexical_score=%s source=%r domain=%r sub_domain=%r",
                    rank, doc.metadata.get("_qdrant_rank"), doc.metadata.get("_retrieval_origin"),
                    doc.metadata.get("_lexical_matched_terms", []), doc.metadata.get("_score"),
                    doc.metadata.get("_rerank_score"), doc.metadata.get("_topic_match_score"),
                    doc.metadata.get("_specific_topic_match"), doc.metadata.get("_lexical_match_score"),
                    doc.metadata.get("filename") or doc.metadata.get("source") or doc.metadata.get("document_name"),
                    doc.metadata.get("domain", ""), doc.metadata.get("sub_domain", ""),
                )
        return selected


def get_retriever() -> QdrantRetriever:
    """Return a retriever compatible with the existing RAG workflow."""
    return QdrantRetriever(top_k=settings.top_k)
