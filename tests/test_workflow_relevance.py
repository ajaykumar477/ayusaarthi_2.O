from langchain_core.documents import Document

from backend.app.rag.workflow import _deterministic_kb_grade


def test_deterministic_grade_rejects_unrelated_ayush_chunks():
    docs = [
        Document(
            page_content=(
                "The AYUSH Quality Mark certificate requires an application, "
                "inspection, and payment of the prescribed fee."
            )
        ),
        Document(
            page_content=(
                "Manufacturers must maintain records and comply with quality "
                "control requirements for botanical products."
            )
        ),
    ]

    assert _deterministic_kb_grade(
        "What are the statutory rules and restrictions for advertising AYUSH formulations?",
        docs,
    ) == "weak"


def test_deterministic_grade_accepts_advertising_evidence():
    docs = [
        Document(
            page_content=(
                "The Act prohibits advertisements for drugs that claim to diagnose, "
                "cure, mitigate, treat, or prevent specified diseases."
            )
        )
    ]

    assert _deterministic_kb_grade(
        "What are the statutory rules and restrictions for advertising AYUSH formulations?",
        docs,
    ) == "good"


def test_deterministic_grade_uses_matching_index_domain():
    docs = [
        Document(
            page_content="Advertising registration information for regional products.",
            metadata={"domain": "06_ADVERTISING"},
        )
    ]

    assert _deterministic_kb_grade(
        "What are the statutory restrictions for advertising AYUSH formulations?",
        docs,
    ) == "good"
