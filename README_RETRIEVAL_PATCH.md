# Query-time retrieval quality patch — ingestion untouched

This patch responds to a diagnostic run where the AYUSH advertising question retrieved Ayurvedic ingredient/formulation chunks with Qdrant scores around 0.116–0.124, yet the deterministic evidence grader returned `good`.

## Files included

- `backend/app/rag/vectorstore.py`: keeps NVIDIA Nemotron query embeddings in `input_type="query"`; retrieves a wider dense candidate pool (minimum 32 or 4× requested `top_k`), applies lightweight query-term/topic reranking to the retrieved candidates, removes exact duplicate chunk text within the result set, and logs reranking scores when debug mode is enabled.
- `backend/app/rag/workflow.py`: tightens deterministic evidence grading so a topic-specific question such as advertising must have that topic explicitly represented in the retrieved text plus additional question/legal-detail overlap. A broad AYUSH/pharmacopoeia label by itself is not sufficient.
- `backend/app/core/config.py`: defines `rag_candidate_k` and keeps the existing opt-in retrieval diagnostic settings.

## Explicitly unchanged

No ingestion files are included. This patch does NOT change Google Drive discovery or downloads, text extraction, chunking, the document embedding request, Qdrant point insertion, payload creation during ingestion, SQLite/PostgreSQL writes, collection names, vector dimensions, or existing stored vectors. It does not reindex or mutate Qdrant.

## Apply in a separate test copy

1. Back up the current `backend/app/rag/vectorstore.py`, `backend/app/rag/workflow.py`, and `backend/app/core/config.py`.
2. Extract this ZIP at the repository root, preserving paths. It replaces only those three files.
3. In the repository-root `.env`, use:

   ```env
   RAG_RETRIEVAL_DEBUG=true
   RAG_RETRIEVAL_EXCERPT_CHARS=320
   RAG_CANDIDATE_K=32
   ```

4. Restart the correct FastAPI process from the project root (your browser has been using `localhost:8080`).
5. Test the exact same question: `What are the statutory rules and restrictions for advertising AYUSH formulations?`
6. Review `RAG_RERANKED_CHUNK`, `RAG_RETRIEVED_CHUNK`, `RAG_EVIDENCE_REJECTED`, and `RAG_EVIDENCE_GRADE` lines.

If no retrieved chunks contain advertising-related provisions, the strict grader marks KB evidence weak. Configure `ENABLE_WEB_FALLBACK=true` only if you want the workflow to use Tavily when the private KB lacks relevant evidence; otherwise it returns the insufficient-evidence path rather than asserting that irrelevant chunks answer the question.

## NVIDIA input mode caveat

The query path uses `input_type="query"`. The pre-existing ingestion code omits `input_type`; NVIDIA's Nemotron documentation recommends `passage` during indexing and `query` during retrieval. This patch deliberately leaves ingestion unchanged per the project requirement. If reranking/relevance grading still cannot surface the right document, verify how the existing vectors were embedded before considering any reindexing.

Debug mode logs part of the user's question and retrieved excerpts. Use only in a trusted local test environment and disable it afterward with `RAG_RETRIEVAL_DEBUG=false`.
