# Ayusaarthi

An end-to-end **Forward Deployed Engineer (FDE) project** that turns a notebook-style Agentic RAG workflow into a deployable internal product using **LangGraph, FastAPI, Qdrant Cloud, Neon PostgreSQL, NVIDIA embeddings, Groq, Tavily, HTML, CSS, and JavaScript**.

---

## 1. Business Problem

### Customer
**NovaRetail**, a fictional 3,000-employee retail company.

### Problem
The internal IT team maintains many documents: VPN instructions, password rules, MFA policy, software installation rules, laptop troubleshooting guides, and service-desk runbooks.

Employees still create repetitive support tickets because:

- They do not know where the correct document is.
- Traditional keyword search returns too many results.
- A normal chatbot may hallucinate an answer.
- Internal documents can be incomplete or outdated.
- Some questions require current vendor information from the public web.

### Example
An employee asks:

> **“How do I connect to the company VPN from home?”**

The answer exists in the private company KB, so the system should **not search the public internet**.

Another employee asks:

> **“What is the latest Microsoft Teams outage guidance?”**

The internal KB may not contain current outage information. The system should recognize weak private evidence, use an external search, grade that evidence, and answer with an external-source warning.

### Business Goal
Build a secure IT Support Copilot that:

1. Searches trusted private knowledge first.
2. Checks whether retrieved evidence is good enough.
3. Uses web search only when private knowledge is insufficient.
4. Rewrites weak queries and retries.
5. Generates grounded answers.
6. Shows the decision path for transparency and debugging.
7. Lets authorized staff add new company documents.

---

## 2. Why This Is an FDE Project

A Forward Deployed Engineer does more than create an LLM notebook. The FDE must turn the customer's problem into a usable product.

```text
Customer Problem
      ↓
Discovery & Requirements
      ↓
Solution Architecture
      ↓
Data / Knowledge Integration
      ↓
Agentic RAG Development
      ↓
API Development
      ↓
User Interface
      ↓
Security + Audit + Testing
      ↓
Deployment
      ↓
Observe + Improve
```

This repository demonstrates each layer.

---

## 3. Simple Architecture

```text
                   ┌─────────────────────┐
                   │   Employee / User   │
                   └──────────┬──────────┘
                              │
                              ▼
                   ┌─────────────────────┐
                   │ HTML/CSS/JavaScript │
                   │      Web UI         │
                   └──────────┬──────────┘
                              │ POST /api/chat
                              ▼
                   ┌─────────────────────┐
                   │       FastAPI       │
                   └──────────┬──────────┘
                              │
                              ▼
                   ┌─────────────────────┐
                   │     LangGraph       │
                   │ Agentic RAG Control │
                   └──────────┬──────────┘
                              │
               ┌──────────────┴──────────────┐
               │                             │
               ▼                             ▼
       ┌───────────────┐              ┌──────────────┐
       │ Private KB    │              │ Tavily Web   │
       │ Qdrant Cloud  │              │ Search       │
       └───────┬───────┘              └──────┬───────┘
               │                             │
               └──────────────┬──────────────┘
                              ▼
                     ┌────────────────┐
                     │ Groq LLM       │
                     │ Grounded Answer│
                     └────────────────┘
```

---

## 4. Agentic RAG Workflow

This follows the same core implementation pattern as the reference notebook.

```text
Question
   ↓
[1] Route Question
   ├── Greeting / simple chat ─────────────→ Direct Answer
   │
   └── IT support question
                ↓
[2] Retrieve from Private Qdrant KB
                ↓
[3] Grade Private Evidence
       ┌────────┴────────┐
       │                 │
     GOOD               WEAK
       │                 │
       ▼                 ▼
Generate from KB    [4] Tavily Web Search
                         ↓
                  [5] Grade Web Evidence
                    ┌────┴─────┐
                    │          │
                  GOOD        WEAK
                    │          │
                    ▼          ▼
              Generate Web  [6] Rewrite Query
                               ↓
                         Retry Private KB
                               ↓
                        Max retry reached?
                               ↓
                    Insufficient Evidence
```

### Why Agentic?

Normal RAG does approximately this:

```text
Question → Retrieve → Generate
```

This project makes decisions:

```text
Question
 → Route
 → Retrieve
 → Evaluate evidence
 → Choose KB or Web
 → Rewrite if needed
 → Retry
 → Generate grounded answer
```

The system therefore controls **what to do next** based on its current state.

---

## 5. Main Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| Agent workflow | LangGraph | Stateful routing and conditional decisions |
| LLM | Groq | Routing, grading, rewriting, answer generation |
| Embeddings | NVIDIA `nvidia/nemotron-3-embed-1b` | Remote 2048-dimensional embeddings |
| Vector DB | Qdrant Cloud | Private Ayusaarthi knowledge base |
| Audit and metadata | Neon PostgreSQL | Durable ingestion and chat records |
| External search | Tavily | Fallback when company KB is insufficient |
| API | FastAPI | Backend and REST endpoints |
| Frontend | HTML/CSS/JavaScript | Employee-facing interface |
| Audit | SQLite | Basic decision-path logging |
| Packaging | Docker | Reproducible deployment |

---

## 6. Project Structure

```text
Enterprise-IT-Support-Agentic-RAG-Copilot/
│
├── backend/
│   ├── app/                       # FastAPI, RAG, ingestion and audit code
│   ├── ingest_sample_kb.py        # Sample knowledge-base ingestion
│   ├── sync_drive.py              # Google Drive synchronization
│   ├── colab_bulk_ingest.py       # Bulk ingestion utility
│   ├── requirements.txt           # Backend dependencies
│   └── run.py                     # Backend development entry point
│
├── frontend/
│   ├── templates/index.html       # Server-rendered application shell
│   └── static/                    # CSS, JavaScript and images
│
├── data/
│   └── sample_kb/
│       ├── company_it_handbook.md
│       └── service_desk_runbook.md
│
├── tests/
│   └── test_ingestion.py
│
├── uploads/
├── .env.example
├── Dockerfile
└── README.md
```

---

## 7. Setup

### Step 1 — Create virtual environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

macOS/Linux:

```bash
source venv/bin/activate
```

### Step 2 — Install dependencies

```bash
pip install -r backend/requirements.txt
```

### Step 3 — Configure environment

Copy `.env.example` to `.env` in the project root and fill in the values for your environment:

```env
# Chat answer generation (OpenAI-compatible API, such as Groq)
OPENAI_API_KEY=your_chat_api_key_here
OPENAI_BASE_URL=https://api.groq.com/openai/v1
OPENAI_MODEL=openai/gpt-oss-120b

# External search fallback
TAVILY_API_KEY=your_tavily_api_key_here

# NVIDIA embeddings
NVIDIA_API_KEY=your_nvidia_api_key_here
EMBEDDING_API_BASE_URL=https://integrate.api.nvidia.com/v1
EMBEDDING_API_MODEL=nvidia/nemotron-3-embed-1b
EMBEDDING_DIMENSION=2048

# Qdrant Cloud
QDRANT_URL=https://your-cluster.cloud.qdrant.io:6333
QDRANT_API_KEY=your_qdrant_api_key_here
QDRANT_COLLECTION_NAME=enterprise-it-support-kb-v1

# Neon PostgreSQL
DATABASE_URL=your_neon_connection_string

# Security
ADMIN_API_KEY=change-me-in-production

# Google Drive
GOOGLE_DRIVE_AUTH_MODE=service_account
GOOGLE_DRIVE_ROOT_FOLDER_ID=your_root_folder_id
GOOGLE_DRIVE_IGNORED_FOLDER_IDS=folder_id_to_skip_1,folder_id_to_skip_2
GOOGLE_SERVICE_ACCOUNT_JSON=your_service_account_json
```

#### Environment Variable Reference

| Variable | Description | Example | Required |
|---|---|---|---|
| `OPENAI_API_KEY` | API key for the OpenAI-compatible chat provider | `gsk_...` | ✅ Yes |
| `OPENAI_BASE_URL` | Base URL for the chat provider | `https://api.groq.com/openai/v1` | ✅ Yes |
| `NVIDIA_API_KEY` | API key for NVIDIA remote embeddings | `nvapi-...` | ✅ Yes |
| `EMBEDDING_API_MODEL` | NVIDIA embedding model identifier | `nvidia/nemotron-3-embed-1b` | ✅ Yes |
| `EMBEDDING_DIMENSION` | Vector dimension for the embedding model | `2048` | ✅ Yes |
| `TAVILY_API_KEY` | API key for Tavily web search | `tvly-...` | ✅ Yes |
| `ENABLE_WEB_EVIDENCE_GRADING` | Add an extra LLM quality check before web answers | `false` | Optional |
| `QDRANT_URL` | Qdrant Cloud endpoint | `https://...:6333` | ✅ Yes |
| `QDRANT_API_KEY` | Qdrant Cloud API key | `...` | ✅ Yes |
| `QDRANT_COLLECTION_NAME` | Qdrant collection for the current embedding model | `enterprise-it-support-kb-v1` | ✅ Yes |
| `DATABASE_URL` | Neon PostgreSQL connection string | `postgresql://...` | ✅ Yes |
| `GOOGLE_DRIVE_ROOT_FOLDER_ID` | Drive folder to index recursively | `1Abc...` | ✅ For Drive sync |
| `GOOGLE_DRIVE_IGNORED_FOLDER_IDS` | Comma-separated IDs or Drive folder URLs to exclude recursively | `1Abc...,1Xyz...` | Optional |
| `ADMIN_API_KEY` | Secret key for admin endpoints (document ingestion) | `your-secure-key` | ⚠️ Optional (default: `change-me`) |

**⚠️ Important Security Notes:**

- Never commit `.env` to version control. Add it to `.gitignore`.
- Change `ADMIN_API_KEY` to a secure random value in production.
- Use environment variables instead of hardcoding secrets.
- Restrict API key access to only the services that need them.

### Step 4 — Load sample company knowledge

```bash
python -m backend.ingest_sample_kb
```

This demonstrates the RAG ingestion pipeline:

```text
Company Documents
   ↓
Load Documents
   ↓
Chunk Text
   ↓
NVIDIA Embeddings
   ↓
Qdrant Cloud
```

### Google Drive synchronization

Run an incremental Drive sync from the repository root:

```bash
python -m backend.sync_drive
```

The sync scans the configured Drive root recursively. Set
`GOOGLE_DRIVE_IGNORED_FOLDER_IDS` in the actual root `.env` file (not only in
`.env.example`) to exclude folders and all descendants. Folder IDs,
comma-separated values, and Drive folder URLs are supported.

Before the first indexing run, validate the Neon, Qdrant, and NVIDIA
connections:

```bash
python -m backend.check_connections
```

### Step 5 — Run the application

```bash
python -m backend.run
```

Open:

```text
http://127.0.0.1:8080
```

FastAPI API docs:

```text
http://127.0.0.1:8080/docs
```

---

## 8. Classroom Demo Scenarios

### Demo A — Private KB Success

Ask:

> **How do I connect to the company VPN from home?**

Expected path:

```text
Router → KB
Private KB Retrieval
KB Grade → GOOD
Generate from Private KB
```

Teaching point:

> Trusted internal company knowledge is preferred. No public web call is necessary.

---

### Demo B — Company Policy Question

Ask:

> **Can IT support ask me to share my MFA code?**

The internal handbook says employees must never share passwords or MFA codes with support personnel.

Expected path:

```text
Router → KB
Private KB Retrieval
KB Grade → GOOD
Private KB Answer
```

Teaching point:

> RAG allows the model to answer using company-specific information it was never trained on.

---

### Demo C — External / Current Information

Ask:

> **What is the latest Microsoft Teams outage guidance?**

Expected path when internal documents do not answer it:

```text
Router → KB
Private KB Retrieval
KB Grade → WEAK
Tavily Search
Web Grade → GOOD
Web Answer
```

Teaching point:

> Agentic RAG can choose another information source rather than blindly answering from irrelevant vectors.

---

### Demo D — Query Rewrite

Ask a deliberately vague question such as:

> **My work communication app is acting strange after the new update. What should I do?**

If both KB and first external retrieval are weak, the workflow can rewrite the query and retry.

Teaching point:

> Retrieval failure does not immediately mean failure. An agent can improve the search query and try again while using a retry guard to avoid loops.

---

### Demo E — Direct Conversation

Ask:

> **Hello!**

Expected path:

```text
Router → DIRECT
Direct Answer
```

Teaching point:

> Not every message should trigger expensive vector search or web search.

---

## 9. Document Upload Demo

The sidebar contains **Add Company Document**.

Use the `ADMIN_API_KEY` from `.env`.

Upload one of:

- `.pdf`
- `.txt`
- `.md`
- `.docx`

The backend performs:

```text
Upload
  ↓
Validate Type
  ↓
Load Text
  ↓
Recursive Chunking
  ↓
Embeddings
  ↓
Qdrant Indexing
  ↓
Immediately Available for Retrieval
```

This is useful in an FDE demonstration because the customer does not want to edit Python every time a new policy is published.

---

## 10. API Endpoints

### `GET /api/health`

Health check.

### `POST /api/chat`

Request:

```json
{
  "question": "How do I reset my company password?"
}
```

Response contains:

```json
{
  "answer": "...",
  "source_used": "private_kb",
  "trace": [
    "Router → KB",
    "Private KB retrieval → 4 chunks",
    "KB evidence grade → GOOD",
    "Answer generation → PRIVATE KB"
  ],
  "citations": []
}
```

### `POST /api/ingest`

Protected by the `X-Admin-Key` request header.

Uploads a document and adds its chunks to Qdrant Cloud.

---

## Qdrant chunk payload validation

Google Drive ingestion writes exactly these nine fields to each Qdrant point:
`chunk_id`, `document_id`, `domain`, `sub_domain`, `chunk_type`, `section_label`,
`chunk_order`, `char_count`, and `chunk_text`. File names, Drive links, hashes,
timestamps, and processing status remain in the SQLite ingestion registry.

Run the read-only validator against a bounded sample of the configured collection
with:

```powershell
python -m app.services.qdrant_validation --limit 100
```

The validator reports missing or unexpected payload keys, invalid values,
character-count and chunk-order errors, and collection vector dimension
mismatches. It does not update, delete, or recreate a collection. Existing
legacy points should be reviewed using this report before an explicitly
approved migration.
#   a y u s a a r t h i _ 2 . O  
 