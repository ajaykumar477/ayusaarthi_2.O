# Backend deployment: Render + Neon + Qdrant Cloud + Google Drive

This backend stores **ingestion metadata and chat audit history in Neon PostgreSQL**, and stores chunk vectors/payloads in Qdrant Cloud. NVIDIA embeddings are generated through an OpenAI-compatible remote embeddings API so the web service does not download or load an embedding model locally.

## Important behavior

- The new default Qdrant collection is `enterprise-it-support-kb-v1` (2048-dimensional cosine vectors).
- The application never deletes or recreates a collection during startup. The first indexing run creates the new collection if it does not exist.
- Because the target collection is new, the first full sync must reprocess the monitored Drive files. The metadata migration utility marks imported file records as `pending` and intentionally does not reuse point IDs from the old collection.
- SQLite is only used by the one-time migration utility. Normal API execution uses PostgreSQL.
- The frontend is separate. The API enables CORS for origins listed in `FRONTEND_ORIGINS`.
- On Render Free, do not rely on a thread inside the sleeping web process for scheduled work. Trigger the sync endpoint externally. A sample GitHub Actions workflow is in `deployment/drive-sync.yml.example`.

## 1. Create Neon PostgreSQL

1. Create a Neon project and database.
2. Copy its connection string. Prefer Neon's pooled connection string for a web application; keep `sslmode=require` in the connection string.
3. Set `DATABASE_URL` in Render's backend service environment variables. The service creates the required tables at startup.
4. The same database stores separate `ingestion_files`, `ingestion_chunks`, and `query_audit` tables.
5. Keep `sslmode=require` in `DATABASE_URL`. The pool validates connections when they are checked out and recycles them before they become stale, which avoids errors such as `SSL connection has been closed unexpectedly` after the Render service has been idle. The defaults are `POSTGRES_POOL_MAX_LIFETIME_SECONDS=1800` and `POSTGRES_POOL_MAX_IDLE_SECONDS=300`.
6. For local migration/preflight work, merge the variables from `backend/.env.example` into the repository-root `.env` (the settings module reads that root file), or export them in your shell. Do not replace an existing `.env` blindly, and never commit it. In particular, change any old `QDRANT_COLLECTION_NAME=it-support-kb` entry to `QDRANT_COLLECTION_NAME=enterprise-it-support-kb-v1` for this new index; an existing `.env` value overrides the code default.

## 2. Configure embeddings

The default provider is OpenRouter, using the paid `nvidia/nemotron-3.5-embed-1b` slug:

- `EMBEDDING_PROVIDER=openrouter`
- `OPENROUTER_API_KEY=<OpenRouter API key>`
- `OPENROUTER_BASE_URL=https://openrouter.ai/api/v1`
- `OPENROUTER_EMBEDDING_MODEL=nvidia/nemotron-3.5-embed-1b` (do not use `:free`)
- `OPENROUTER_SEND_INPUT_TYPE=true`
- `EMBEDDING_DIMENSION=2048`

Set `EMBEDDING_FALLBACK_PROVIDER=nvidia` and `NVIDIA_API_KEY` only when NVIDIA direct should be used as a fallback. NVIDIA direct retains `EMBEDDING_API_BASE_URL`, `EMBEDDING_API_MODEL`, and `EMBEDDING_DOCUMENT_INPUT_TYPE=passage`; queries use `query`. The embedding API key is separate from `OPENAI_API_KEY`, which is used for answer generation.

The retired `nvidia/nemotron-3-embed-1b` model returns HTTP 410. NVIDIA HTTP 400 responses containing `DEGRADED` indicate that its hosted function has no healthy instances. Transient errors are retried; if configured, the fallback is then tried, and chat returns HTTP 503 if both providers fail. If OpenRouter returns a 400 mentioning `input_type`, set `OPENROUTER_SEND_INPUT_TYPE=false`. OpenRouter HTTP 401 indicates a bad/missing key; HTTP 402 indicates insufficient account credit or billing setup. Never use a `:free` model for this configuration.

The paid OpenRouter slug is the same Nemotron model/vector space and produces its native 2048-dimensional vectors. Changing providers does not change the Qdrant collection settings or stored data and does not require re-ingestion.

## 3. Configure Qdrant Cloud

Set `QDRANT_URL`, `QDRANT_API_KEY`, and `QDRANT_COLLECTION_NAME=enterprise-it-support-kb-v1`. Store `QDRANT_URL` as one line with no surrounding quotes or trailing whitespace. The application trims accidental surrounding whitespace, but the GitHub secret should still be corrected at the source. The new collection is created on first ingestion if absent. Confirm that no vectors are stored in this new collection before initial indexing; do not manually point the backend at the old collection if you intend a clean rebuild.

Payloads retain the existing canonical fields and add `content_hash` so recovery/reconciliation can validate which source-file version a point belongs to. The validator in `app/services/qdrant_validation.py` recognizes this field.

## 4. Configure Google Drive service-account access

1. In Google Cloud Console, enable the Google Drive API and create a service account with a JSON key.
2. Copy the service-account JSON into Render's `GOOGLE_SERVICE_ACCOUNT_JSON` environment variable. Do not upload the key into GitHub or store it in the repository.
3. Share the monitored Google Drive root folder with the service account's `client_email`, granting at least Viewer access.
4. Set `GOOGLE_DRIVE_AUTH_MODE=service_account` and `GOOGLE_DRIVE_ROOT_FOLDER_ID` to the folder ID.
5. Optional: set `GOOGLE_DRIVE_IGNORED_FOLDER_IDS` to comma-separated folder IDs or Drive folder URLs to exclude recursively. For local use, configure this in the repository-root `.env`, not only in `.env.example`.

The backend no longer silently starts a local browser OAuth flow when deployed. To use OAuth for local development instead, explicitly set `GOOGLE_DRIVE_AUTH_MODE=oauth` and provide valid `credentials.json` and `token.json` locally.

## 5. Configure Render

Use the repository root as the Render service root directory so the Python package path `backend.*` resolves correctly.

**Choose one deployment mode:**

- **Native Python runtime:** Build command `pip install -r backend/requirements.txt`; start command `uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT`.
- **Docker runtime:** The repository screenshot showed a root-level `Dockerfile`, but that file was not included in the uploaded backend ZIP, so it could not be checked. If Render uses Docker, update the root `Dockerfile` to install `backend/requirements.txt` and launch `backend.app.main:app`. An example is included as `backend/Dockerfile.render.example`; copy it to the repository root as `Dockerfile` if suitable for your project. Compare your root `.dockerignore` with `backend/.dockerignore.render.example` and ensure it excludes `.env`, Google credential/token files, SQLite databases, virtual environments and Python caches. Do not overwrite project-specific ignore rules without reviewing them.

Configure all required environment variables listed in `.env.example` in the Render Dashboard. At minimum, for API startup and ingestion you need `DATABASE_URL`, `QDRANT_URL`, `QDRANT_API_KEY`, `ADMIN_API_KEY`, `OPENROUTER_API_KEY`, `GOOGLE_DRIVE_ROOT_FOLDER_ID`, and `GOOGLE_SERVICE_ACCOUNT_JSON`. Chat answer generation also requires `OPENAI_API_KEY`; web fallback requires `TAVILY_API_KEY`.

Before the bulk index, run this preflight from the repository root on a machine with those environment variables configured:

```bash
python -m backend.check_connections
```

It checks Neon PostgreSQL, verifies or creates the new Qdrant collection, and makes one small remote embedding request. It does not add test vectors to Qdrant. The Google Drive permission setup is verified on the first sync.

Render Free has an ephemeral filesystem and spins down when idle, so do not rely on SQLite, local uploads, or an in-process scheduler for durable state. Uploaded attachment files are processed from memory; the persisted vector data lives in Qdrant.

## 6. Migrate existing SQLite data once

Run this from the repository root on a machine that has the existing `data/ingestion.db` and `data/audit.db`, and has the backend dependencies installed. Make sure `DATABASE_URL` points to the intended Neon database first.

```bash
python -m backend.migrate_sqlite_to_postgres
```

By default the script reads `data/ingestion.db` and `data/audit.db`. It imports file metadata as `pending` and imports chat audit rows without copying old chunk IDs into the new collection. If Neon already contains ingestion file records, the script refuses to reset them unless `--force` is explicitly passed.

Keep the SQLite files until you verify migration. Do not put the SQLite databases or credentials in the deployment repository. If you cannot find a usable SQLite file, skip migration; the initial Drive sync will rebuild the registry from source documents.

## 7. Run the initial full indexing job

For hundreds of documents on Render Free, the most reliable option is to run the provided bulk ingestion command from your local machine or Colab, using the same `DATABASE_URL`, Qdrant variables, remote embedding API key, and service-account access. This avoids relying on a sleeping 512 MB web service for a long initial job.

From the repository root, after setting the environment:

```bash
python -m backend.colab_bulk_ingest --project-root .
```

Despite the historical script name, it now writes metadata into Neon PostgreSQL and vectors into Qdrant Cloud. Review the JSON summary and `/api/admin/ingestion/status` afterward. Failed files can be retried using the admin endpoints or `python -m backend.sync_drive --retry-failed`.

## 8. Automatic future Google Drive updates

For Render Free, use GitHub Actions as the scheduled runner. This runs the sync process on a GitHub-hosted runner instead of starting a long background task inside the Render web service, which can spin down when idle.

1. Copy `backend/deployment/drive-sync.yml.example` to `.github/workflows/drive-sync.yml` at the repository root.
2. Add these GitHub repository **Actions secrets**: `DATABASE_URL`, `QDRANT_URL`, `QDRANT_API_KEY`, `OPENROUTER_API_KEY`, and `GOOGLE_SERVICE_ACCOUNT_JSON`. Add `NVIDIA_API_KEY` only if you configure NVIDIA as a fallback.
3. Add the repository **Actions variables** `GOOGLE_DRIVE_ROOT_FOLDER_ID` and optionally `GOOGLE_DRIVE_IGNORED_FOLDER_IDS`, `OPENROUTER_SITE_URL`, `OPENROUTER_APP_NAME`, and `EMBEDDING_FALLBACK_PROVIDER`.
4. Share the monitored Drive root folder with the service account `client_email` in the JSON, granting at least Viewer access.
5. Run the workflow manually once to test it. By default, it is scheduled every 6 hours (UTC). GitHub-hosted runners have their own execution limits; the workflow is configured with a 180-minute timeout.
6. After the run, review the GitHub Actions logs and use `GET /api/admin/ingestion/status` (with the admin key) to inspect the database registry. The backend service must be awake for the status API call, but ingestion itself is performed by the workflow runner.

If the values are stored under a GitHub Actions **Environment** instead of repository secrets, add
`environment: <environment-name>` to the job in `.github/workflows/drive-ingestion.yml`. Without
that binding, `${{ secrets.DATABASE_URL }}` is empty in the runner even though the value appears in
the Environment settings. The current workflow uses the `ayusaarthi` environment.

The sync performs a recursive Drive inventory scan. It re-embeds new/changed content and skips unchanged content when the PostgreSQL registry and Qdrant points validate correctly. A rename updates metadata without requiring embeddings if the extracted content has not changed. The deletion policy defaults to `mark`; set `DRIVE_DELETE_POLICY=delete` only if you explicitly want missing files' vectors deleted. The workflow uses `concurrency` to avoid overlapping scheduled/manual runs.

## 9. Verify deployment

- `GET /` returns API service status and docs path.
- `GET /api/health` checks API and PostgreSQL availability.
- `GET /docs` opens FastAPI's API docs.
- `POST /api/admin/drive/sync` with `X-Admin-Key` triggers sync.
- `GET /api/admin/ingestion/status` shows file/chunk processing status.
- Run `python -m backend.app.services.qdrant_validation --limit 100` from the repository root to validate a sample of Qdrant payloads.
- Test chat with one known question after the initial indexing is complete.

A `POST /api/chat` error should now include a traceback in Render's service logs under `Chat request failed`; in production, the client receives a generic error instead of internal exception details.
