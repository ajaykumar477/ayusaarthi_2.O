# Backend

This FastAPI backend supports Google Drive ingestion, text extraction/chunking, NVIDIA remote embedding generation, Qdrant Cloud vector storage, Neon PostgreSQL ingestion metadata, and PostgreSQL chat-audit storage.

- Local development and deployment instructions: [`DEPLOYMENT.md`](DEPLOYMENT.md)
- Render/Neon environment variable template: [`.env.example`](.env.example)
- GitHub Actions scheduled Drive sync sample: [`deployment/drive-sync.yml.example`](deployment/drive-sync.yml.example)

From the repository root, install dependencies and run locally:

```bash
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8080
```

Configure `DATABASE_URL`, Qdrant settings, embedding API settings, and Google Drive credentials first. Run `python -m backend.check_connections` before the initial index to validate Neon, Qdrant, and remote embeddings. The deployed frontend should call this API origin; set `FRONTEND_ORIGINS` to the exact frontend origin(s).
