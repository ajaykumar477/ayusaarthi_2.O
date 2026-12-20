# Ayusaarthi — Enterprise IT Support Agentic RAG Copilot

An end-to-end **Forward Deployed Engineer (FDE) project** that turns a notebook-style Agentic RAG workflow into a deployable internal product.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![LangGraph](https://img.shields.io/badge/Agent-LangGraph-orange)
![Qdrant](https://img.shields.io/badge/VectorDB-Qdrant%20Cloud-red)
![PostgreSQL](https://img.shields.io/badge/DB-Neon%20PostgreSQL-336791)

**Stack:** LangGraph · FastAPI · Qdrant Cloud · Neon PostgreSQL · NVIDIA Nemotron embeddings via OpenRouter · Groq · Tavily · HTML / CSS / JavaScript

---

## Table of Contents

1. [Overview](#1-overview)
2. [Business Problem](#2-business-problem)
3. [Why This Is an FDE Project](#3-why-this-is-an-fde-project)
4. [Architecture](#4-architecture)
5. [Agentic RAG Workflow](#5-agentic-rag-workflow)
6. [Technology Stack](#6-technology-stack)
7. [Project Structure](#7-project-structure)
8. [Getting Started](#8-getting-started)
9. [Knowledge Ingestion](#9-knowledge-ingestion)
10. [Demo Scenarios](#10-demo-scenarios)
11. [API Reference](#11-api-reference)
12. [Qdrant Payload Validation](#12-qdrant-payload-validation)

---

## 1. Overview

Ayusaarthi is a secure **IT Support Copilot** for internal employees. It answers questions from trusted private company documents first, checks whether the retrieved evidence is good enough, and only falls back to public web search when it is not.

**Key capabilities**

- Searches the private knowledge base (Qdrant Cloud) first.
- Grades retrieved evidence before answering.
- Falls back to Tavily web search only when private knowledge is insufficient.
- Rewrites weak queries and retries, with a retry guard to prevent loops.
- Generates grounded answers with citations.
- Shows the full decision path (trace) for transparency and debugging.
- Lets authorized staff upload new company documents without touching code.

---

## 2. Business Problem

### Customer

**NovaRetail**, a fictional 3,000-employee retail company.

### Problem

The internal IT team maintains many documents: VPN instructions, password rules, MFA policy, software installation rules, laptop troubleshooting guides, and service-desk runbooks. Employees still raise repetitive support tickets because:

- They do not know where the correct document is.
- Traditional keyword search returns too many results.
- A normal chatbot may hallucinate an answer.
- Internal documents can be incomplete or outdated.
- Some questions require current vendor information from the public web.

### Example

| Employee asks | Where the answer lives | Expected behaviour |
|---|---|---|
| "How do I connect to the company VPN from home?" | Private company KB | Answer from the KB. **Do not** search the public internet. |
| "What is the latest Microsoft Teams outage guidance?" | Not in the KB (current vendor info) | Detect weak private evidence, search the web, grade it, and answer with an **external-source warning**. |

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

## 3. Why This Is an FDE Project

A Forward Deployed Engineer does more than build an LLM notebook. The FDE turns the customer's problem into a usable product. This repository demonstrates every layer of that journey:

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

---

## 4. Architecture

```mermaid
flowchart TD
    U[Employee / User] --> FE[HTML / CSS / JavaScript Web UI]
    FE -->|POST /api/chat| API[FastAPI]
    API --> LG[LangGraph - Agentic RAG Control]
    LG --> KB[(Private KB - Qdrant Cloud)]
    LG --> WEB[Tavily Web Search]
    KB --> LLM[Groq LLM - Grounded Answer]
    WEB --> LLM
    API --> PG[(Neon PostgreSQL - Ingestion and Chat Records)]
```

---

## 5. Agentic RAG Workflow

### Workflow diagram

```mermaid
flowchart TD
    Q([Question]) --> R{1. Route question}
    R -->|Greeting / simple chat| D[Direct answer]
    R -->|IT support question| K[2. Retrieve from private Qdrant KB]
    K --> G{3. Grade private evidence}
    G -->|GOOD| A1[Generate answer from KB]
    G -->|WEAK| W[4. Tavily web search]
    W --> WG{5. Grade web evidence}
    WG -->|GOOD| A2[Generate answer from web]
    WG -->|WEAK| RW[6. Rewrite query]
    RW --> M{Max retries reached?}
    M -->|No| K
    M -->|Yes| X[Insufficient evidence response]
```

### Why "Agentic"?

| Approach | Flow |
|---|---|
| **Normal RAG** | Question → Retrieve → Generate |
| **Agentic RAG (this project)** | Question → Route → Retrieve → Evaluate evidence → Choose KB or Web → Rewrite if needed → Retry → Generate grounded answer |

The system controls **what to do next** based on its current state, instead of blindly answering from whatever was retrieved.

---

## 6. Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| Agent workflow | LangGraph | Stateful routing and conditional decisions |
| LLM | Groq | Routing, grading, rewriting, answer generation |
| Embeddings | NVIDIA `nvidia/nemotron-3.5-embed-1b` | Remote 2048-dimensional embeddings |
| Vector DB | Qdrant Cloud | Private Ayusaarthi knowledge base |
| Audit and metadata | Neon PostgreSQL | Durable ingestion and chat records |
| External search | Tavily | Fallback when the company KB is insufficient |
| API | FastAPI | Backend and REST endpoints |
| Frontend | HTML / CSS / JavaScript | Employee-facing interface |
| Audit | SQLite | Basic decision-path logging |
| Packaging | Docker | Reproducible deployment |

---

## 7. Project Structure

```text
Enterprise-IT-Support-Agentic-RAG-Copilot/
│
├── backend/
│   ├── app/                      # FastAPI, RAG, ingestion and audit code
│   ├── ingest_sample_kb.py       # Sample knowledge-base ingestion
│   ├── sync_drive.py             # Google Drive synchronization
│   ├── colab_bulk_ingest.py      # Bulk ingestion utility
│   ├── requirements.txt          # Backend dependencies
│   └── run.py                    # Backend development entry point
│
├── frontend/
│   ├── templates/index.html      # Server-rendered application shell
│   └── static/                   # CSS, JavaScript and images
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

## 8. Getting Started

### Step 1 — Create a virtual environment

```bash
python -m venv venv
```

Activate it:

```bash
# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 2 — Install dependencies

```bash
pip install -r backend/requirements.txt
```

### Step 3 — Configure environment variables

Copy `.env.example` to `.env` in the project root and fill in the values for your environment:

```env
# Chat answer generation (OpenAI-compatible API, such as Groq)
OPENAI_API_KEY=your_chat_api_key_here
OPENAI_BASE_URL=https://api.groq.com/openai/v1
OPENAI_MODEL=openai/gpt-oss-120b

# External search fallback
TAVILY_API_KEY=your_tavily_api_key_here

# Embeddings (the selected model is vector-space compatible with existing Qdrant data)
EMBEDDING_PROVIDER=openrouter
EMBEDDING_FALLBACK_PROVIDER=
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_EMBEDDING_MODEL=nvidia/nemotron-3.5-embed-1b
OPENROUTER_SEND_INPUT_TYPE=true
OPENROUTER_SITE_URL=
OPENROUTER_APP_NAME=
# NVIDIA direct is optional, for example when selected as the fallback provider.
NVIDIA_API_KEY=your_nvidia_api_key_here
EMBEDDING_API_BASE_URL=https://integrate.api.nvidia.com/v1
EMBEDDING_API_MODEL=nvidia/nemotron-3.5-embed-1b
EMBEDDING_DOCUMENT_INPUT_TYPE=passage
EMBEDDING_DIMENSION=2048
EMBEDDING_API_TIMEOUT_SECONDS=90
EMBEDDING_BATCH_SIZE=4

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

#### Environment variable reference

| Variable | Description | Example | Required |
|---|---|---|---|
| `OPENAI_API_KEY` | API key for the OpenAI-compatible chat provider | `gsk_...` | ✅ Yes |
| `OPENAI_BASE_URL` | Base URL for the chat provider | `https://api.groq.com/openai/v1` | ✅ Yes |
| `EMBEDDING_PROVIDER` | Primary embedding provider (`openrouter` or `nvidia`) | `openrouter` | Optional |
| `EMBEDDING_FALLBACK_PROVIDER` | Optional fallback provider (`openrouter`, `nvidia`, or empty) | empty | Optional |
| `OPENROUTER_API_KEY` | OpenRouter API key; required when OpenRouter is selected | — | Conditional |
| `OPENROUTER_BASE_URL` | OpenRouter API base URL | `https://openrouter.ai/api/v1` | Optional |
| `OPENROUTER_EMBEDDING_MODEL` | Paid OpenRouter Nemotron model slug; do not add `:free` | `nvidia/nemotron-3.5-embed-1b` | Optional |
| `OPENROUTER_SEND_INPUT_TYPE` | Send NVIDIA's `query` / `passage` input type to OpenRouter | `true` | Optional |
| `OPENROUTER_SITE_URL` | Optional value sent as `HTTP-Referer` | — | Optional |
| `OPENROUTER_APP_NAME` | Optional value sent as `X-Title` | — | Optional |
| `NVIDIA_API_KEY` | NVIDIA API key; required when NVIDIA is selected | `nvapi-...` | Conditional |
| `EMBEDDING_API_BASE_URL` | NVIDIA direct API base URL | `https://integrate.api.nvidia.com/v1` | Optional |
| `EMBEDDING_API_MODEL` | NVIDIA direct embedding model identifier | `nvidia/nemotron-3.5-embed-1b` | Optional |
| `EMBEDDING_API_TIMEOUT_SECONDS` | Timeout budget per provider request, including retries | `90` | Optional |
| `EMBEDDING_DOCUMENT_INPUT_TYPE` | NVIDIA model input type for indexing (`passage`; queries always use `query`) | `passage` | Optional |
| `EMBEDDING_DIMENSION` | Required native vector dimension; must remain `2048` | `2048` | ✅ Yes |
| `EMBEDDING_BATCH_SIZE` | Number of document texts per embedding request | `4` | Optional |
| `TAVILY_API_KEY` | API key for Tavily web search | `tvly-...` | ✅ Yes |
| `ENABLE_WEB_EVIDENCE_GRADING` | Adds an extra LLM quality check before web answers | `false` | Optional |
| `QDRANT_URL` | Qdrant Cloud endpoint | `https://...:6333` | ✅ Yes |
| `QDRANT_API_KEY` | Qdrant Cloud API key | `...` | ✅ Yes |
| `QDRANT_COLLECTION_NAME` | Existing Qdrant collection | `enterprise-it-support-kb-v1` | ✅ Yes |
| `DATABASE_URL` | Neon PostgreSQL connection string | `postgresql://...` | ✅ Yes |
| `GOOGLE_DRIVE_ROOT_FOLDER_ID` | Drive folder to index recursively | `1Abc...` | ✅ For Drive sync |
| `GOOGLE_DRIVE_IGNORED_FOLDER_IDS` | Comma-separated IDs or Drive folder URLs to exclude recursively | `1Abc...,1Xyz...` | Optional |
| `ADMIN_API_KEY` | Secret key for admin endpoints (document ingestion) | `your-secure-key` | ⚠️ Optional (default: `change-me`) |

> **⚠️ Security notes**
>
> - Never commit `.env` to version control. Add it to `.gitignore`.
> - Change `ADMIN_API_KEY` to a secure random value in production.
> - Use environment variables instead of hardcoding secrets.
> - Restrict API key access to only the services that need them.

### Step 4 — Validate service connections

Before the first indexing run, validate the Neon, Qdrant, and configured embedding provider:

```bash
python -m backend.check_connections
```

### Step 5 — Load the sample company knowledge

```bash
python -m backend.ingest_sample_kb
```

### Step 6 — Run the application

```bash
python -m backend.run
```

| URL | Purpose |
|---|---|
| http://127.0.0.1:8080 | Web application |
| http://127.0.0.1:8080/docs | FastAPI interactive API docs |

---

## 9. Knowledge Ingestion

### Ingestion pipeline

```mermaid
flowchart LR
    A[Company documents] --> B[Load documents]
    B --> C[Chunk text]
    C --> D[Remote Nemotron embeddings]
    D --> E[(Qdrant Cloud)]
```

### Option A — Google Drive sync

Run an incremental Drive sync from the repository root:

```bash
python -m backend.sync_drive
```

- The sync scans the configured Drive root **recursively**.
- Set `GOOGLE_DRIVE_IGNORED_FOLDER_IDS` in the actual root `.env` file (not only in `.env.example`) to exclude folders and all their descendants.
- Folder IDs, comma-separated values, and Drive folder URLs are all supported.

### Option B — Upload from the web UI

The sidebar contains **Add Company Document**. Enter the `ADMIN_API_KEY` from `.env` and upload one of the supported types:

| Supported formats |
|---|
| `.pdf` · `.txt` · `.md` · `.docx` |

The backend then performs:

```text
Upload → Validate Type → Load Text → Recursive Chunking → Embeddings → Qdrant Indexing → Immediately Available for Retrieval
```

This matters in an FDE engagement: the customer should not have to edit Python every time a new policy is published.

---

## 10. Demo Scenarios

| Demo | Ask | Expected path | Teaching point |
|---|---|---|---|
| **A — Private KB success** | *How do I connect to the company VPN from home?* | Router → KB → Private KB retrieval → KB grade **GOOD** → Generate from private KB | Trusted internal knowledge is preferred; no public web call is needed. |
| **B — Company policy** | *Can IT support ask me to share my MFA code?* | Router → KB → Private KB retrieval → KB grade **GOOD** → Private KB answer | RAG lets the model answer with company-specific information it was never trained on. The handbook says employees must never share passwords or MFA codes with support staff. |
| **C — External / current info** | *What is the latest Microsoft Teams outage guidance?* | Router → KB → Private KB retrieval → KB grade **WEAK** → Tavily search → Web grade **GOOD** → Web answer | Agentic RAG can choose another information source instead of answering from irrelevant vectors. |
| **D — Query rewrite** | *My work communication app is acting strange after the new update. What should I do?* | KB weak → web weak → **Rewrite query** → retry (bounded by a retry guard) | Retrieval failure is not final: the agent can improve the query and try again without looping forever. |
| **E — Direct conversation** | *Hello!* | Router → **DIRECT** → Direct answer | Not every message needs an expensive vector or web search. |

---

## 11. API Reference

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `GET` | `/api/health` | None | Health check |
| `POST` | `/api/chat` | None | Ask a question and receive a grounded answer with its decision trace |
| `POST` | `/api/ingest` | `X-Admin-Key` header | Upload a document and add its chunks to Qdrant Cloud |

### `POST /api/chat`

**Request**

```json
{
  "question": "How do I reset my company password?"
}
```

**Response**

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

| Field | Description |
|---|---|
| `answer` | The generated, grounded answer |
| `source_used` | Which source produced the answer (for example `private_kb`) |
| `trace` | Step-by-step decision path taken by the agent |
| `citations` | Sources supporting the answer |

---

## 12. Qdrant Payload Validation

Google Drive ingestion writes **exactly nine fields** to each Qdrant point:

| # | Field |
|---|---|
| 1 | `chunk_id` |
| 2 | `document_id` |
| 3 | `domain` |
| 4 | `sub_domain` |
| 5 | `chunk_type` |
| 6 | `section_label` |
| 7 | `chunk_order` |
| 8 | `char_count` |
| 9 | `chunk_text` |

File names, Drive links, hashes, timestamps, and processing status stay in the **SQLite ingestion registry**, not in Qdrant.

Run the read-only validator against a bounded sample of the configured collection:

```powershell
python -m app.services.qdrant_validation --limit 100
```

The validator reports:

- Missing or unexpected payload keys
- Invalid values
- Character-count and chunk-order errors
- Collection vector-dimension mismatches

It **does not** update, delete, or recreate a collection. Review the report for any legacy points before running an explicitly approved migration.

### Troubleshooting embedding requests

- **HTTP 410 from NVIDIA:** `nvidia/nemotron-3-embed-1b` was retired on 2026-11-23. Its successor `nvidia/nemotron-3.5-embed-1b` has the same 2048-dimensional embedding space. The OpenRouter provider uses that same model; this provider/model switch does not require re-ingestion or any Qdrant collection/data changes.
- **HTTP 400 containing `DEGRADED`:** NVIDIA's hosted function has no healthy instances. Requests retry with backoff; if configured, the other provider is attempted once after retries. If both providers fail, chat returns HTTP 503 temporarily. This response indicates a provider-side outage.
- **HTTP 400 mentioning `input_type`:** NVIDIA's [Nemotron NIM API reference](https://build.nvidia.com/nvidia/nemotron-3_5-embed-1b/apireference) requires `query` for retrieval and `passage` for indexing. OpenRouter's [generic embeddings docs](https://openrouter.ai/docs/api-reference/embeddings) give other examples such as `search_query` / `search_document`, while its [Nemotron-specific request schema](https://openrouter.ai/nvidia/nemotron-3.5-embed-1b/llms.txt) does not list `input_type`. This app sends the model-specific NVIDIA values by default; if OpenRouter rejects the field, set `OPENROUTER_SEND_INPUT_TYPE=false`. NVIDIA direct continues to send its required input type.
- **Do not use the `:free` slug:** `nvidia/nemotron-3.5-embed-1b:free` is NVIDIA-hosted and can share the same degraded endpoint. Use the paid slug `nvidia/nemotron-3.5-embed-1b`; startup validation rejects a model ending in `:free`.
- **OpenRouter HTTP 401 / 402:** Check that `OPENROUTER_API_KEY` is correct and present in the service environment (401), and that the OpenRouter account has available credit/billing enabled (402).
- **Fallback configuration:** Set `EMBEDDING_PROVIDER=openrouter` for the primary and optionally `EMBEDDING_FALLBACK_PROVIDER=nvidia` with `NVIDIA_API_KEY`. `EMBEDDING_FALLBACK_ENABLED` has been removed; the fallback provider is selected explicitly. Never choose an unrelated embedding model for this collection.

To compare the selected provider against three existing Qdrant passage vectors without modifying the collection, provide the selected provider's API key plus `QDRANT_URL` and `QDRANT_API_KEY`, then run:

```bash
python scripts/check_embedding_compat.py --provider openrouter
```

Omit `--provider` to use `EMBEDDING_PROVIDER`; use `--provider nvidia` to verify NVIDIA direct. The check reads stored text as determined by the ingestion payload builder, embeds it as a passage, and reports cosine similarity. It prints PASS only when all sampled similarities are at least 0.95.
