
import numpy as np
import pytest

from src.retrieval import retriever


# =====================================================
# HELPER: MOCK CHROMADB RESPONSE
# =====================================================

def mock_search_result(
    destination="Ajanta Caves",
    similarity=0.7561
):
    distance = 1 - similarity

    return {
        "ids": [["test_chunk_1"]],
        "documents": [["Test tourism information"]],
        "metadatas": [[
            {
                "destination_name": destination,
                "region": "WEST",
                "state": "Maharashtra",
                "source_url": "https://example.com"
            }
        ]],
        "distances": [[distance]]
    }


class FakeModel:
    def encode(self, *args, **kwargs):
        return np.array([0.1, 0.2])


class FakeCollection:
    def __init__(self, response):
        self.response = response
        self.query_args = None

    def count(self):
        return 20

    def query(self, **kwargs):
        self.query_args = kwargs
        return self.response


def setup_mock_retrieval(monkeypatch, response):
    """Inject fake model/store so tests do not require local data or downloads."""
    fake_collection = FakeCollection(response)
    monkeypatch.setattr(retriever, "get_collection", lambda: fake_collection)
    monkeypatch.setattr(retriever, "get_embedding_model", lambda: FakeModel())
    monkeypatch.setattr(
        retriever,
        "get_destination_metadata",
        lambda: [{"destination_name": "Ajanta Caves"},
                 {"destination_name": "Mysore Palace (Mysuru Palace)"},
                 {"destination_name": "Red Fort"}],
    )
    return fake_collection


# =====================================================
# 1. DESTINATION DETECTION TESTS
# =====================================================

def test_detect_ajanta_caves(monkeypatch):
    setup_mock_retrieval(monkeypatch, mock_search_result())

    result = retriever.detect_destination(
        "Tell me about Ajanta Caves"
    )

    assert result == "Ajanta Caves"


def test_detect_mysore_palace_alias(monkeypatch):
    setup_mock_retrieval(monkeypatch, mock_search_result())

    result = retriever.detect_destination(
        "Tell me about Mysuru Palace"
    )

    assert result == "Mysore Palace (Mysuru Palace)"


def test_unknown_destination_returns_none(monkeypatch):
    setup_mock_retrieval(monkeypatch, mock_search_result())

    result = retriever.detect_destination(
        "Tell me about an imaginary monument"
    )

    assert result is None


# =====================================================
# 2. RETRIEVAL TESTS
# =====================================================

def test_retrieve_known_destination(monkeypatch):

    response = mock_search_result()

    setup_mock_retrieval(monkeypatch, response)

    result = retriever.retrieve_information(
        "Tell me about Ajanta Caves",
        top_k=3
    )

    assert len(result) == 1

    assert result[0]["destination"] == "Ajanta Caves"

    assert result[0]["similarity"] == 0.7561


def test_destination_filter_is_applied(monkeypatch):

    captured = {}

    def fake_query(**kwargs):
        captured.update(kwargs)

        return mock_search_result()

    fake_collection = FakeCollection(mock_search_result())
    fake_collection.query = fake_query
    monkeypatch.setattr(retriever, "get_collection", lambda: fake_collection)
    monkeypatch.setattr(retriever, "get_embedding_model", lambda: FakeModel())
    monkeypatch.setattr(retriever, "get_destination_metadata", lambda: [{"destination_name": "Ajanta Caves"}])

    retriever.retrieve_information(
        "Tell me about Ajanta Caves"
    )

    assert captured["where"] == {
        "destination_name": "Ajanta Caves"
    }


def test_low_similarity_result_is_rejected(monkeypatch):

    response = mock_search_result(
        destination="Red Fort",
        similarity=0.3929
    )

    setup_mock_retrieval(monkeypatch, response)

    result = retriever.retrieve_information(
        "Tell me about an unknown monument"
    )

    assert result == []


def test_generic_query_does_not_force_destination_filter(
    monkeypatch
):

    captured = {}

    def fake_query(**kwargs):
        captured.update(kwargs)

        return mock_search_result()

    fake_collection = FakeCollection(mock_search_result())
    fake_collection.query = fake_query
    monkeypatch.setattr(retriever, "get_collection", lambda: fake_collection)
    monkeypatch.setattr(retriever, "get_embedding_model", lambda: FakeModel())
    monkeypatch.setattr(retriever, "get_destination_metadata", lambda: [{"destination_name": "Ajanta Caves"}])

    retriever.retrieve_information(
        "Tell me about ancient Indian architecture"
    )

    assert "where" not in captured


# =====================================================
# 3. INPUT VALIDATION TESTS
# =====================================================

@pytest.mark.parametrize(
    "query",
    [
        "",
        "   ",
        None,
        123
    ]
)
def test_invalid_query_raises_error(query):

    with pytest.raises(ValueError):

        retriever.retrieve_information(query)


@pytest.mark.parametrize(
    "top_k",
    [
        0,
        -1,
        1.5,
        True
    ]
)
def test_invalid_top_k_raises_error(top_k):

    with pytest.raises(ValueError):

        retriever.retrieve_information(
            "Ajanta Caves",
            top_k=top_k
        )


@pytest.mark.parametrize(
    "threshold",
    [
        -1.1,
        1.1,
        "0.45",
        True
    ]
)
def test_invalid_similarity_threshold_raises_error(
    threshold
):

    with pytest.raises(ValueError):

        retriever.retrieve_information(
            "Ajanta Caves",
            min_similarity=threshold
        )
