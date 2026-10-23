from langchain_core.documents import Document

from backend.app.services.ingestion import (
    build_qdrant_payload,
    derive_taxonomy,
    section_label_for_chunk,
)


def test_taxonomy_uses_domain_and_first_child_folder():
    assert derive_taxonomy("01_INDIA_IP/Patents/Granted") == (
        "01_INDIA_IP",
        "patents",
    )


def test_taxonomy_defaults_to_inbox_root():
    assert derive_taxonomy("") == ("00_INBOX", "_root")


def test_taxonomy_normalizes_windows_paths_and_nested_folder_names():
    assert derive_taxonomy(r"01_INDIA_IP\Geographical Indications\National") == (
        "01_INDIA_IP",
        "geographical_indications",
    )


def test_section_label_prefers_heading():
    chunk = Document(page_content="# Filing requirements\nDetails")
    assert section_label_for_chunk(chunk, 1) == "Filing requirements"


def test_section_label_falls_back_deterministically():
    chunk = Document(page_content="Details without a heading")
    assert section_label_for_chunk(chunk, 3) == "Fallback Chunk 3"


def test_canonical_payload_values_are_derived_from_stored_text():
    text = "A chunk with exact characters."
    payload = build_qdrant_payload(
        Document(page_content=text),
        document_id="drive-file-1",
        chunk_order=1,
    )
    assert set(payload) == {
        "chunk_id",
        "document_id",
        "content_hash",
        "domain",
        "sub_domain",
        "chunk_type",
        "section_label",
        "chunk_order",
        "char_count",
        "chunk_text",
    }
    assert payload["char_count"] == len(payload["chunk_text"])
    assert payload["content_hash"] == ""


def test_payload_uses_chunk_type_from_chunk_metadata():
    payload = build_qdrant_payload(
        Document(page_content="Section content", metadata={"chunk_type": "section_based"}),
        document_id="drive-file-1",
        chunk_order=1,
    )
    assert payload["chunk_type"] == "section_based"
