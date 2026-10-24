from unittest.mock import patch

from backend.app.rag import vectorstore


def test_qdrant_client_trims_secret_whitespace():
    vectorstore._qdrant_client = None
    try:
        with patch.object(vectorstore.settings, "qdrant_url", "  https://qdrant.example:6333\n"):
            with patch.object(vectorstore.settings, "qdrant_api_key", "  api-key\n"):
                with patch("backend.app.rag.vectorstore.QdrantClient") as client_class:
                    vectorstore.get_qdrant_client()

        client_class.assert_called_once_with(
            url="https://qdrant.example:6333",
            api_key="api-key",
            timeout=60,
        )
    finally:
        vectorstore._qdrant_client = None
