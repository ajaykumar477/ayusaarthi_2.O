"""
Document loading, text extraction, and chunking service.

Supports local files and Google Drive exports. Adds CSV, XLSX loaders
beyond the original PDF/TXT/MD/DOCX set.
"""
import csv
import logging
import re
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from docx import Document as DocxDocument

from backend.app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

SUPPORTED = {".pdf", ".txt", ".md", ".docx", ".csv", ".xlsx"}

# Map Google Drive export MIME types to file extensions for extraction
GOOGLE_EXPORT_MAP = {
    "application/vnd.google-apps.document": (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".docx",
    ),
    "application/vnd.google-apps.spreadsheet": (
        "text/csv",
        ".csv",
    ),
    "application/vnd.google-apps.presentation": (
        "application/pdf",
        ".pdf",
    ),
    "application/vnd.google-apps.drawing": (
        "application/pdf",
        ".pdf",
    ),
}


def load_file(path: Path) -> list[Document]:
    """Load a local file and return LangChain Documents."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return PyPDFLoader(str(path)).load()
    if suffix in {".txt", ".md"}:
        return TextLoader(str(path), encoding="utf-8").load()
    if suffix == ".docx":
        return _load_docx(path)
    if suffix == ".csv":
        return _load_csv(path)
    if suffix == ".xlsx":
        return _load_xlsx(path)
    raise ValueError(f"Unsupported file type: {suffix}")


def load_bytes(content: bytes, filename: str, mime_type: str = "") -> list[Document]:
    """
    Load document content from in-memory bytes.
    Used for Google Drive downloads without writing to persistent storage.
    """
    import tempfile
    suffix = Path(filename).suffix.lower()
    mime_suffix = _mime_to_suffix(mime_type) if mime_type else ""
    # Google Drive names can retain extensions such as .gdoc or .gsheet.
    # Prefer the MIME type when the filename suffix is not a loader format.
    if suffix not in SUPPORTED and mime_suffix:
        suffix = mime_suffix
    if suffix not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {suffix} (file: {filename})")

    # Write to temp file for loaders that require a path
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)
    try:
        docs = load_file(tmp_path)
        # Replace temp path metadata with the original filename
        for doc in docs:
            doc.metadata["source"] = filename
        return docs
    finally:
        try:
            tmp_path.unlink()
        except OSError:
            pass


def _load_docx(path: Path) -> list[Document]:
    """Extract text from a DOCX file."""
    doc = DocxDocument(str(path))
    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    return [Document(page_content=text, metadata={"source": str(path)})]


def _load_csv(path: Path) -> list[Document]:
    """Load a CSV as a single document with all rows as text."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        rows = list(reader)
    if not rows:
        return []
    header = rows[0]
    lines = []
    for row in rows[1:]:
        record = ", ".join(f"{h}: {v}" for h, v in zip(header, row) if v.strip())
        if record:
            lines.append(record)
    text = "\n".join(lines)
    return [Document(page_content=text, metadata={"source": str(path)})]


def _load_xlsx(path: Path) -> list[Document]:
    """Load each sheet of an XLSX file as a separate document."""
    from openpyxl import load_workbook
    wb = load_workbook(str(path), read_only=True, data_only=True)
    docs = []
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            continue
        header = [str(c) if c is not None else "" for c in rows[0]]
        lines = []
        for row in rows[1:]:
            record = ", ".join(
                f"{h}: {v}" for h, v in zip(header, row)
                if v is not None and str(v).strip()
            )
            if record:
                lines.append(record)
        if lines:
            text = "\n".join(lines)
            docs.append(Document(
                page_content=text,
                metadata={"source": str(path), "sheet": sheet_name},
            ))
    wb.close()
    return docs


def _mime_to_suffix(mime_type: str) -> str:
    """Map common MIME types to file extensions."""
    if mime_type in GOOGLE_EXPORT_MAP:
        return GOOGLE_EXPORT_MAP[mime_type][1]
    mime_map = {
        "application/pdf": ".pdf",
        "text/plain": ".txt",
        "text/markdown": ".md",
        "text/csv": ".csv",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    }
    return mime_map.get(mime_type, "")


def chunk_documents(
    docs: Iterable[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """Split documents into chunks using RecursiveCharacterTextSplitter."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.ingestion_chunk_size,
        chunk_overlap=chunk_overlap or settings.ingestion_chunk_overlap,
        add_start_index=True,
    )
    return splitter.split_documents(list(docs))


def derive_taxonomy(folder_path: str) -> tuple[str, str]:
    """Map a Drive folder path to the configured domain taxonomy."""
    normalized_path = str(folder_path or "").replace("\\", "/")
    parts = [
        re.sub(r"\s+", "_", part.strip())
        for part in normalized_path.split("/")
        if part.strip()
    ]
    domain = parts[0].upper() if parts else "00_INBOX"
    sub_domain = parts[1] if len(parts) > 1 else "_root"
    if sub_domain != "_root":
        sub_domain = re.sub(r"[\s-]+", "_", sub_domain).lower()
    return domain, sub_domain


def section_label_for_chunk(chunk: Document, chunk_order: int) -> str:
    """Use parser-provided headings, otherwise a deterministic fallback label."""
    section = chunk.metadata.get("section_label")
    if isinstance(section, str) and section.strip():
        return section.strip()

    first_line = next(
        (line.strip() for line in chunk.page_content.splitlines() if line.strip()),
        "",
    )
    if first_line.startswith("#"):
        heading = first_line.lstrip("#").strip()
        if heading:
            return heading
    return f"Fallback Chunk {chunk_order}"


def build_qdrant_payload(
    chunk: Document,
    *,
    document_id: str,
    chunk_order: int,
    folder_path: str = "",
    domain: str | None = None,
    sub_domain: str | None = None,
    chunk_type: str = "fallback_fixed",
    content_hash: str = "",
) -> dict:
    """Build the only payload shape written to Qdrant."""
    derived_domain, derived_sub_domain = derive_taxonomy(folder_path)
    chunk_text = str(chunk.page_content)
    resolved_chunk_type = chunk.metadata.get("chunk_type") or chunk_type
    return {
        "chunk_id": chunk_order,
        "document_id": str(document_id),
        "content_hash": str(content_hash or ""),
        "domain": str(domain or derived_domain),
        "sub_domain": str(sub_domain or derived_sub_domain),
        "chunk_type": str(resolved_chunk_type),
        "section_label": section_label_for_chunk(chunk, chunk_order),
        "chunk_order": chunk_order,
        "char_count": len(chunk_text),
        "chunk_text": chunk_text,
    }
