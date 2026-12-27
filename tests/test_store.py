import pytest
from qdrant_client import QdrantClient

from app import store


@pytest.fixture(autouse=True)
def temporary_qdrant(monkeypatch):
    """An empty Qdrant that lives in memory for one test."""
    client = QdrantClient(":memory:")
    monkeypatch.setattr(store, "get_client", lambda: client)


def chunk(text, course="LLMs", filename="lecture1.pdf", page=1):
    return {"text": text, "course": course, "filename": filename, "page": page}


def test_search_before_any_upload_returns_nothing():
    assert store.search("attention") == []


def test_search_finds_the_right_chunk_with_its_page():
    store.save_document(
        [
            chunk("Attention lets a model focus on relevant words.", page=3),
            chunk("Bananas are rich in potassium.", page=7),
        ]
    )
    best = store.search("How does a model focus on words?")[0]
    assert (best["filename"], best["page"]) == ("lecture1.pdf", 3)


def test_uploading_again_replaces_the_old_version():
    store.save_document([chunk("old text about attention")])
    store.save_document([chunk("new text about attention")])
    assert [c["text"] for c in store.search("attention")] == [
        "new text about attention"
    ]


def test_same_filename_in_two_courses_stays_separate():
    store.save_document([chunk("attention in language models", course="LLMs")])
    store.save_document([chunk("attention in psychology", course="Psychology")])
    assert len(store.search("attention")) == 2
    only = store.search("attention", course="Psychology")
    assert [c["text"] for c in only] == ["attention in psychology"]
