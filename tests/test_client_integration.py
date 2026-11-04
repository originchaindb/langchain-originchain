"""Application-managed SDK credentials flow through the framework adapter."""

import httpx
import pytest
from langchain_core.embeddings import Embeddings
from originchain import Client, OCAuthError

from langchain_originchain import OriginChainVectorStore


class Precomputed(Embeddings):
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


def test_rotating_credentials_preserve_auth_error_and_client_ownership():
    tokens = iter(["expired", "current", "still-owned"])
    requests, events = [], []

    def handle(request):
        requests.append(request.headers["Authorization"])
        if len(requests) == 1:
            return httpx.Response(401, json={"code": "token_expired"})
        return httpx.Response(200, json=[])

    with Client(
        url="https://fixture.invalid/opaque/db",
        token_provider=lambda: next(tokens),
        transport=httpx.MockTransport(handle),
        on_request=events.append,
    ) as client:
        store = OriginChainVectorStore(client=client, table="docs", dim=2, embedding=Precomputed())
        with pytest.raises(OCAuthError):
            store.similarity_search_by_vector([1.0, 0.0])
        assert requests == ["Bearer expired"]
        store.similarity_search_by_vector([1.0, 0.0])
        # The application can continue using its own SDK client after store calls.
        client.vector_topk("docs", query=[1.0, 0.0], dim=2, k=1)
    assert requests == ["Bearer expired", "Bearer current", "Bearer still-owned"]
    assert [event.error_kind for event in events] == ["authentication", None, None]
    assert all(event.operation == "vector" for event in events)
    assert "current" not in repr(events)
