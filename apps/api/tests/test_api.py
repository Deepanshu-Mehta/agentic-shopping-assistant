"""HTTP layer tests: request validation, response shape and error codes.
The pipelines are replaced by stubs, so no API keys, Qdrant or Postgres are needed."""

import pytest
from fastapi.testclient import TestClient

from api.agents.checkpointer import CheckpointerUnavailableError
from api.api import agents as agents_endpoint
from api.api import endpoints as rag_endpoint
from api.app import app
from api.llm import MissingAPIKeyError

REFERENCE = {"id": "B01", "description": "USB-C cable", "rating": 4.5, "price": 9.99, "image": "https://img/1.jpg"}


@pytest.fixture
def client():
    with TestClient(app) as client:
        yield client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_agent_chat_returns_thread_id(client, monkeypatch):
    calls = []

    def fake_run_agent(question, thread_id=None, metadata=None):
        calls.append((question, thread_id))
        return {
            "thread_id": thread_id or "new-thread",
            "answer": "Here you go",
            "references": [REFERENCE],
            "question_relevant": True,
            "iterations": 2,
        }

    monkeypatch.setattr(agents_endpoint, "run_agent", fake_run_agent)

    first = client.post("/agent/chat", json={"question": "USB-C cable?"}).json()
    assert first["thread_id"] == "new-thread"
    assert first["references"][0]["price"] == 9.99
    assert first["request_id"]

    second = client.post("/agent/chat", json={"question": "cheapest?", "thread_id": first["thread_id"]}).json()
    assert second["thread_id"] == "new-thread"
    assert calls == [("USB-C cable?", None), ("cheapest?", "new-thread")]


@pytest.mark.parametrize("payload", [{"question": ""}, {"question": "hi", "thread_id": "a b/../c"}])
def test_agent_chat_validation(client, payload):
    assert client.post("/agent/chat", json=payload).status_code == 422


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (MissingAPIKeyError("GEMINI_API_KEY is not set"), 400),
        (CheckpointerUnavailableError("Can't connect to the conversation database"), 503),
        (RuntimeError("Gemini is down"), 502),
    ],
)
def test_agent_chat_errors(client, monkeypatch, error, status):
    def failing_run_agent(*args, **kwargs):
        raise error

    monkeypatch.setattr(agents_endpoint, "run_agent", failing_run_agent)
    assert client.post("/agent/chat", json={"question": "hi"}).status_code == status


def test_rag_chat(client, monkeypatch):
    monkeypatch.setattr(
        rag_endpoint,
        "rag_pipeline",
        lambda question, top_k, langsmith_extra=None: {"answer": "A cable", "references": [REFERENCE]},
    )
    response = client.post("/rag/chat", json={"question": "cable", "top_k": 3})
    assert response.status_code == 200
    assert response.json()["answer"] == "A cable"
    assert client.post("/rag/chat", json={"question": "cable", "top_k": 50}).status_code == 422
