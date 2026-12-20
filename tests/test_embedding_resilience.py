import asyncio
import io
import json
from unittest.mock import AsyncMock, patch
from urllib.error import HTTPError

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from backend.app.api import routes
from backend.app.core.config import Settings
from backend.app.rag import vectorstore


def _success_response(vectors=None, indexes=None):
    vectors = vectors or [[0.1, 0.2]]
    indexes = indexes or list(range(len(vectors)))
    return io.BytesIO(json.dumps({
        "data": [
            {"index": index, "embedding": vector}
            for index, vector in zip(indexes, vectors)
        ],
    }).encode())


def _http_error(status, body):
    return HTTPError(
        url="https://embedding.example/v1/embeddings",
        code=status,
        msg="request failed",
        hdrs=None,
        fp=io.BytesIO(body.encode()),
    )


@pytest.fixture
def configured_settings():
    with patch.multiple(
        vectorstore.settings,
        embedding_provider="openrouter",
        embedding_fallback_provider="",
        nvidia_api_key="test-nvidia-key",
        embedding_api_base_url="https://integrate.api.nvidia.com/v1",
        embedding_api_model="nvidia/nemotron-3.5-embed-1b",
        embedding_api_timeout_seconds=10,
        embedding_document_input_type="passage",
        openrouter_api_key="test-openrouter-key",
        openrouter_base_url="https://openrouter.ai/api/v1",
        openrouter_embedding_model="nvidia/nemotron-3.5-embed-1b",
        openrouter_send_input_type=True,
        openrouter_site_url="",
        openrouter_app_name="",
        embedding_dimension=2,
        embedding_batch_size=4,
    ):
        yield


def test_openrouter_success_and_request_payload(configured_settings):
    with patch(
        "backend.app.rag.vectorstore.urlopen", return_value=_success_response()
    ) as urlopen:
        result = vectorstore.embed_documents(["chunk text"])

    request = urlopen.call_args.args[0]
    assert request.full_url == "https://openrouter.ai/api/v1/embeddings"
    assert request.get_header("Authorization") == "Bearer test-openrouter-key"
    assert json.loads(request.data) == {
        "input": ["chunk text"],
        "model": "nvidia/nemotron-3.5-embed-1b",
        "input_type": "passage",
        "encoding_format": "float",
    }
    assert "dimensions" not in json.loads(request.data)
    assert result == [[0.4472135954999579, 0.8944271909999159]]


def test_nvidia_provider_retains_native_request_fields(configured_settings):
    with patch(
        "backend.app.rag.vectorstore.urlopen", return_value=_success_response()
    ) as urlopen:
        vectorstore.embed_documents(["chunk text"], provider="nvidia")

    request = urlopen.call_args.args[0]
    assert request.full_url == "https://integrate.api.nvidia.com/v1/embeddings"
    assert json.loads(request.data) == {
        "input": ["chunk text"],
        "model": "nvidia/nemotron-3.5-embed-1b",
        "encoding_format": "float",
        "input_type": "passage",
        "truncate": "END",
    }


def test_embedding_response_is_sorted_by_index(configured_settings):
    with patch(
        "backend.app.rag.vectorstore.urlopen",
        return_value=_success_response([[0, 1], [1, 0]], indexes=[1, 0]),
    ):
        result = vectorstore.embed_documents(["first", "second"])

    assert result == [[1.0, 0.0], [0.0, 1.0]]


def test_wrong_vector_length_raises_clear_error(configured_settings):
    with patch(
        "backend.app.rag.vectorstore.urlopen",
        return_value=_success_response([[0.1, 0.2, 0.3]]),
    ):
        with pytest.raises(RuntimeError, match="dimension 3, expected 2"):
            vectorstore.embed_documents(["chunk text"])


def test_missing_embedding_data_is_an_error(configured_settings):
    with patch(
        "backend.app.rag.vectorstore.urlopen",
        return_value=io.BytesIO(b'{"data": null}'),
    ):
        with pytest.raises(vectorstore.EmbeddingProviderError, match="malformed"):
            vectorstore.embed_documents(["chunk text"])


def test_embedding_retries_degraded_then_succeeds(configured_settings):
    with patch(
        "backend.app.rag.vectorstore.urlopen",
        side_effect=[_http_error(400, "Function DEGRADED"), _success_response()],
    ) as urlopen, patch("backend.app.rag.vectorstore.time.sleep"):
        assert vectorstore.embed_query("question") == pytest.approx(
            [0.4472135955, 0.894427191]
        )

    assert urlopen.call_count == 2
    assert json.loads(urlopen.call_args.args[0].data)["input_type"] == "query"


@pytest.mark.parametrize(
    "temporary_error",
    [_http_error(429, "rate limited"), _http_error(503, "unavailable"), TimeoutError("timed out")],
)
def test_embedding_retries_transient_failures(configured_settings, temporary_error):
    with patch(
        "backend.app.rag.vectorstore.urlopen",
        side_effect=[temporary_error, _success_response()],
    ) as urlopen, patch("backend.app.rag.vectorstore.time.sleep"):
        vectorstore.embed_query("question")
    assert urlopen.call_count == 2


def test_retry_exhaustion_uses_nvidia_fallback(configured_settings):
    vectorstore.settings.embedding_fallback_provider = "nvidia"
    with patch(
        "backend.app.rag.vectorstore.urlopen",
        side_effect=[
            _http_error(400, "DEGRADED"),
            _http_error(400, "DEGRADED"),
            _http_error(400, "DEGRADED"),
            _success_response(),
        ],
    ) as urlopen, patch("backend.app.rag.vectorstore.time.sleep"):
        assert vectorstore.embed_query("question") == pytest.approx(
            [0.4472135955, 0.894427191]
        )

    assert urlopen.call_count == 4
    assert urlopen.call_args.args[0].full_url == (
        "https://integrate.api.nvidia.com/v1/embeddings"
    )


def test_all_provider_retries_exhausted_raise_provider_error(configured_settings):
    vectorstore.settings.embedding_fallback_provider = "nvidia"
    with patch(
        "backend.app.rag.vectorstore.urlopen",
        side_effect=[_http_error(503, "unavailable")] * 6,
    ) as urlopen, patch("backend.app.rag.vectorstore.time.sleep"):
        with pytest.raises(vectorstore.EmbeddingProviderError, match="fallback failed"):
            vectorstore.embed_query("question")
    assert urlopen.call_count == 6


def test_embedding_does_not_retry_other_client_errors(configured_settings):
    with patch(
        "backend.app.rag.vectorstore.urlopen",
        side_effect=_http_error(401, "invalid key"),
    ) as urlopen:
        with pytest.raises(vectorstore.EmbeddingProviderError, match="401"):
            vectorstore.embed_query("question")
    assert urlopen.call_count == 1


def test_free_model_rejected_by_settings_validation():
    with pytest.raises(ValidationError, match="free variant is NVIDIA-hosted"):
        Settings(_env_file=None, openrouter_embedding_model="nvidia/model:free")


def test_openrouter_input_type_can_be_omitted(configured_settings):
    vectorstore.settings.openrouter_send_input_type = False
    with patch(
        "backend.app.rag.vectorstore.urlopen", return_value=_success_response()
    ) as urlopen:
        vectorstore.embed_query("question")

    assert "input_type" not in json.loads(urlopen.call_args.args[0].data)


def test_chat_returns_friendly_503_when_embedding_providers_fail():
    class FakeRequest:
        headers = {"content-type": "application/json"}

        async def json(self):
            return {"question": "Need help?", "language": "English"}

    with patch(
        "backend.app.api.routes.run_in_threadpool",
        new_callable=AsyncMock,
        side_effect=vectorstore.EmbeddingProviderError(
            "openrouter embeddings failed; nvidia fallback failed"
        ),
    ):
        with pytest.raises(HTTPException) as error:
            asyncio.run(routes.chat(FakeRequest()))

    assert error.value.status_code == 503
    assert error.value.detail == (
        "The retrieval service is temporarily unavailable, please try again in a few minutes"
    )
