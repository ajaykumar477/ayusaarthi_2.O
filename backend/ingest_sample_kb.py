"""
Bulk ingest the local sample knowledge base into Qdrant.

This script loads documents from data/sample_kb/, chunks them,
embeds with NVIDIA, and upserts into the configured Qdrant collection.
"""
from pathlib import Path
from backend.app.core.config import get_settings
from backend.app.services.ingestion import load_file, chunk_documents
from backend.app.rag.vectorstore import add_documents, ensure_collection

settings = get_settings()

folder = Path(settings.sample_kb_dir)
files = [p for p in folder.iterdir() if p.is_file()]

print(f"Loading {len(files)} files from {folder}")
ensure_collection()

all_docs = []
for path in files:
    try:
        docs = load_file(path)
        all_docs.extend(docs)
        print(f"  Loaded: {path.name} ({len(docs)} pages/sections)")
    except ValueError as e:
        print(f"  Skipped: {path.name} — {e}")

chunks = chunk_documents(all_docs)
print(f"Created {len(chunks)} chunks")

ids = add_documents(chunks)
print(f"Indexed {len(files)} files → {len(chunks)} chunks → {len(ids)} Qdrant vectors")