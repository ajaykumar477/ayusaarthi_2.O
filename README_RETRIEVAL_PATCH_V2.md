# Retrieval-only fix v2 (NVIDIA Nemotron)

## Diagnosis from the shared log

The previous reranker assigned `topic_score=1.0` to Ayurvedic food/ingredient chunks for an advertising-rules question. Its advertising alias list included generic terms such as `therapeutic` and standalone `claim(s)`, which occur in unrelated AYUSH monographs (for example, `Label claim`, health benefits, therapeutic properties). Because topic score had 65% weight, these unrelated chunks outranked more specific legal documents.

The new patch removes those overly broad signals, requires a stricter advertising-related signal in the chunk text, down-weights candidates with no strict match, optionally diversifies across relevant source documents, and logs all dense candidates so the next run shows whether a useful legal chunk was retrieved before reranking.

## Files included

- `backend/app/rag/vectorstore.py`
- `backend/app/core/config.py`

No ingestion functions, chunking, document-embedding calls, Google Drive sync, Qdrant insertion, or stored payloads are modified. This patch changes query-time candidate reranking and debug logs only.

## Apply

1. Back up the existing two files.
2. Extract this ZIP at the repository root preserving the `backend/...` paths.
3. In the root `.env`, set:

```env
RAG_RETRIEVAL_DEBUG=true
RAG_RETRIEVAL_EXCERPT_CHARS=320
RAG_CANDIDATE_K=32
RAG_MAX_CHUNKS_PER_DOCUMENT=3
```

`RAG_MAX_CHUNKS_PER_DOCUMENT` limits chunks per source only when more than one distinct document has strict specific-topic matches. It does not cap a single relevant source by itself.

4. Restart the process on port 8080 and run the same advertising question.
5. Inspect `RAG_DENSE_CANDIDATE`, `RAG_RERANKED_CHUNK`, and `RAG_EVIDENCE_GRADE` logs.

If no advertising/legal chunk appears among the dense candidates, query-time reranking alone cannot surface it; next inspect the collection's indexed content and the indexing-vs-query embedding mode. If relevant chunks appear among dense candidates but are not selected, the reranking behavior can be examined from the new logs.

## Optional external web fallback

The supplied diagnostic build defaults `ENABLE_WEB_FALLBACK=false`, so a weak private-KB result becomes an insufficient-evidence response. If you want Tavily to run only after the private evidence is rejected, configure the existing `ENABLE_WEB_FALLBACK=true` and provide `TAVILY_API_KEY`. That setting affects fallback only; it does not alter ingestion or retrieval data.

## Note on NVIDIA input modes

NVIDIA Nemotron-3-Embed-1B requires `input_type="passage"` for indexing and `input_type="query"` for retrieval. This patch leaves ingestion untouched and does not change the vectors already in Qdrant. If dense candidates remain poor, verify the mode used when the current collection was originally indexed before deciding whether any reindexing is necessary.
