import pytest
from fastapi.testclient import TestClient
from openai import OpenAIError
from qdrant_client.http.exceptions import ResponseHandlingException

from app import api, store
from app.graph import nodes

client = TestClient(api.app)
CHUNK = {"text": "LoRA adds small matrices.", "course": "LLMs", "filename": "w10.pdf", "page": 40}


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    monkeypatch.setattr(store, "search", lambda question: [CHUNK])
    monkeypatch.setattr(nodes, "ask_llm", lambda system, user: f"PROMPT: {user}")


def ask():
    return client.post("/ask", json={"question": "What is LoRA?"})


def test_ask_gives_the_llm_the_chunk_and_returns_sources():
    body = ask().json()
    assert "[w10.pdf, p. 40]\nLoRA adds small matrices." in body["answer"]
    assert "What is LoRA?" in body["answer"]
    assert body["sources"] == [{"filename": "w10.pdf", "page": 40}]


def test_no_documents_skips_the_llm(monkeypatch):
    monkeypatch.setattr(store, "search", lambda question: [])
    assert ask().json() == {
        "answer": "No documents found. Upload a PDF first.",
        "sources": [],
    }


def test_llm_down_gives_502(monkeypatch):
    def fail(system, user):
        raise OpenAIError("down")

    monkeypatch.setattr(nodes, "ask_llm", fail)
    assert ask().status_code == 502


def test_qdrant_down_gives_503_but_health_stays_ok(monkeypatch):
    def fail(*args):
        raise ResponseHandlingException(ConnectionError("down"))

    monkeypatch.setattr(store, "search", fail)
    monkeypatch.setattr(store, "get_client", fail)
    assert ask().status_code == 503
    assert client.get("/ready").status_code == 503
    assert client.get("/health").status_code == 200


def upload(filename):
    return client.post(
        "/documents", data={"course": "LLMs"}, files={"file": (filename, b"not a pdf")}
    )


def test_upload_rejects_other_file_types():
    assert upload("notes.txt").status_code == 400


def test_upload_reports_a_broken_pdf():
    assert upload("broken.pdf").status_code == 422
