1. **`backend/requirements.txt`** — Add all required backend libraries such as LangGraph, OpenAI, Qdrant, Tavily, FastAPI, and document loaders.

2. **`.env`** — Configure chat, NVIDIA embedding, Qdrant, Neon, Google Drive, and other environment settings.

3. **`backend/app/core/config.py`** — Load all `.env` configurations into the application using a centralized settings class.

4. **`data/sample_kb/`** — Add sample company IT documents such as VPN, password reset, MFA, and troubleshooting policies.

5. **`backend/app/services/ingestion.py`** — Build the document loading and chunking pipeline for PDF, TXT, Markdown, and DOCX files.

6. **`backend/app/rag/vectorstore.py`** — Call the NVIDIA embedding API, connect with Qdrant, store document vectors, and create the retriever.

7. **`backend/ingest_sample_kb.py`** — Create a simple script that loads the sample documents, chunks them, and uploads them into Qdrant.

8. **`backend/app/rag/state.py`** — Define the LangGraph shared state containing the question, retrieved documents, grades, answer, retries, citations, and trace.

9. **`backend/app/rag/workflow.py`** — Build the main Agentic RAG workflow: **Route → Retrieve → Grade → Web Search → Rewrite/Retry → Generate Answer**.

10. **`backend/app/services/audit.py`** — Add audit logging so you can track questions, sources used, and the agent's execution path.

11. **`backend/app/api/routes.py`** — Create FastAPI endpoints for chatting with the Agentic RAG system, uploading documents, health checks, and audit information.

12. **`backend/app/main.py`** — Create the main FastAPI application and connect the API routes, templates, and static files.

13. **`frontend/templates/index.html`** — Build the main UI structure for chat, Agentic RAG workflow visualization, document upload, sources, and agent trace.

14. **`frontend/static/css/style.css`** — Add styling to make the application look like a professional Ayusaarthi AI product.

15. **`frontend/static/js/app.js`** — Connect the frontend with FastAPI and display answers, citations, source routes, execution traces, and upload results dynamically.

16. **`backend/run.py`** — Create the final application entry point to start the FastAPI server.
