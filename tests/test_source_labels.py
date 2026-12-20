from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.documents import Document

from backend.app.rag import workflow


def test_source_label_uses_title_section_and_page():
    document = Document(
        page_content="Relevant legal evidence.",
        metadata={
            "source": "/knowledge/Patent (Amendment) Act 2002.pdf",
            "section_label": "Section 10",
            "page": 3,
        },
    )

    assert workflow._source_label(document, 1) == (
        "Patent (Amendment) Act 2002.pdf, Section 10, p. 3"
    )


def test_source_label_uses_partial_metadata_and_ignores_fallback_marker():
    document = Document(
        page_content="Relevant legal evidence.",
        metadata={"section_label": "Article 7"},
    )
    fallback_document = Document(
        page_content="Relevant legal evidence.",
        metadata={
            "source": "TKDL overview document.pdf",
            "section_label": "Fallback Chunk 6",
        },
    )

    assert workflow._source_label(document, 2) == "Article 7"
    assert workflow._source_label(fallback_document, 3) == "TKDL overview document.pdf"


def test_source_label_without_metadata_is_generic_and_faq_ids_are_explicit():
    assert workflow._source_label(Document(page_content="Evidence."), 3) == "Source 3"
    assert workflow._source_label(
        Document(page_content="Evidence.", metadata={"section_label": "Q26"}), 4
    ) == "Source 4"
    assert workflow._source_label(
        Document(page_content="Evidence.", metadata={"faq_id": "Q26", "section_label": "Q26"}),
        5,
    ) == "FAQ Q26"


def test_context_uses_human_source_labels_only():
    document = Document(
        page_content="Relevant legal evidence.",
        metadata={
            "source": "Patent Act.pdf",
            "section_label": "Fallback Chunk 10",
        },
    )

    context = workflow._format_kb_context([document])

    assert "[Source: Patent Act.pdf]" in context
    assert "Fallback" not in context
    assert "Fallback Chunk" not in context


def test_final_answer_guard_handles_variants_and_markdown_cells():
    document = Document(
        page_content="Relevant legal evidence.",
        metadata={
            "source": "Patent Act.pdf",
            "section_label": "Fallback Chunk 6",
            "chunk_order": 6,
        },
    )
    result = {
        "answer": (
            "Fallback Chunk 6; fallback chunk 9; FALLBACK CHUNK 6.\n"
            "| Source | fallback chunk 6 |\n|---|---|\n"
        ),
        "kb_docs": [document],
        "citations": [{"title": "Fallback Chunk 6", "section": "fallback chunk 9"}],
    }

    with patch(
        "backend.app.rag.workflow.agent_graph.invoke",
        return_value=result,
    ):
        response = workflow.ask("Question")

    assert response["answer"] == (
        "Patent Act.pdf; Source 9; Patent Act.pdf.\n"
        "| Source | Patent Act.pdf |\n|---|---|\n"
    )
    assert response["citations"] == [
        {"title": "Patent Act.pdf", "section": "Source 9"}
    ]
