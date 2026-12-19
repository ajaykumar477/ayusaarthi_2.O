import asyncio
import io
import json
from unittest.mock import AsyncMock, patch
from urllib.error import HTTPError

import pytest
from fastapi import HTTPException

from backend.app.api import routes
from backend.app.rag import vectorstore


def _success_response(vectors=None):
    return io.BytesIO(json.dumps({
        "data": [{"embedding": vector} for vector in (vectors or [[0.1, 0.2]])],
    }).encode())


def _http_error(status, body):
    return HTTPError(
        url="https://integrate.api.nvidia.com/v1/embeddings",
        code=status,
        msg="request failed",
        hdrs=None,
        fp=io.BytesIO(body.encode()),
    )


def _configured_settings():
    return (
        patch.object(vectorstore.settings, "nvidia_api_key", "test-nvidia-key"),
        patch.object(vectorstore.settings, "embedding_api_model", "nvidia/nemotron-3.5-embed-1b"),
        patch.object(vectorstore.settings, "embedding_api_timeout_seconds", 10),
        patch.object(vectorstore.settings, "embedding_document_input_type", "passage"),
        patch.object(vectorstore.settings, "embedding_fallback_enabled", False),
        patch.object(vectorstore.settings, "openrouter_api_key", ""),
    )


def test_embedding_request_sends_passage_fields_and_omits_dimensions():
    patches = _configured_settings()
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
        with patch("backend.app.rag.vectorstore.urlopen", return_value=_success_response()) as urlopen:
            result = vectorstore._embed_with_nvidia(["chunk text"])

    request = urlopen.call_args.args[0]
    payload = json.loads(request.data)
    assert result == [[0.1, 0.2]]
    assert payload == {
        "input": ["chunk text"],
        "model": "nvidia/nemotron-3.5-embed-1b",
        "input_type": "passage",
        "encoding_format": "float",
        "truncate": "END",
    }


def test_embedding_retries_degraded_then_succeeds():
    patches = _configured_settings()
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
        with patch(
            "backend.app.rag.vectorstore.urlopen",
            side_effect=[_http_error(400, "Function DEGRADED"), _success_response()],
        ) as urlopen, patch("backend.app.rag.vectorstore.time.sleep"):
            assert vectorstore._embed_with_nvidia(["question"], input_type="query") == [[0.1, 0.2]]
    assert urlopen.call_count == 2
    assert json.loads(urlopen.call_args.args[0].data)["input_type"] == "query"


def test_embedding_retry_exhaustion_raises_provider_error():
    patches = _configured_settings()
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
        with patch(
            "backend.app.rag.vectorstore.urlopen",
            side_effect=[_http_error(400, "DEGRADED")] * 3,
        ) as urlopen, patch("backend.app.rag.vectorstore.time.sleep"):
            with pytest.raises(vectorstore.EmbeddingProviderError, match="DEGRADED"):
                vectorstore._embed_with_nvidia(["question"], input_type="query")
    assert urlopen.call_count == 3


def test_embedding_does_not_retry_other_client_errors():
    patches = _configured_settings()
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
        with patch(
            "backend.app.rag.vectorstore.urlopen",
            side_effect=_http_error(401, "invalid key"),
        ) as urlopen:
            with pytest.raises(vectorstore.EmbeddingProviderError, match="401"):
                vectorstore._embed_with_nvidia(["question"], input_type="query")
    assert urlopen.call_count == 1


def test_chat_returns_friendly_503_for_embedding_provider_error():
    class FakeRequest:
        headers = {"content-type": "application/json"}

        async def json(self):
            return {"question": "Need help?", "language": "English"}

    with patch(
        "backend.app.api.routes.run_in_threadpool",
        new_callable=AsyncMock,
        side_effect=vectorstore.EmbeddingProviderError("private provider details"),
    ):
        with pytest.raises(HTTPException) as error:
            asyncio.run(routes.chat(FakeRequest()))

    assert error.value.status_code == 503
    assert error.value.detail == (
        "The retrieval service is temporarily unavailable, please try again in a few minutes"
    )
