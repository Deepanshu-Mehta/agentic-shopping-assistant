"""HTTP layer tests: request validation, response shape and error codes.
The pipelines are replaced by stubs, so no API keys, Qdrant or Postgres are needed."""

import pytest
from fastapi.testclient import TestClient

from api.agents.checkpointer import CheckpointerUnavailableError
from api.api import agents as agents_endpoint
from api.api import endpoints as rag_endpoint
from api.api import feedback as feedback_endpoint
from api.app import app
from api.api.processors.submit_feedback import FeedbackUnavailableError
from api.llm import MissingAPIKeyError

REFERENCE = {"id": "B01", "description": "USB-C cable", "rating": 4.5, "price": 9.99, "image": "https://img/1.jpg"}
TRACE_ID = "019c2f4e-8a7b-7c3d-9e1f-2a3b4c5d6e7f"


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
            "trace_id": TRACE_ID,
        }

    monkeypatch.setattr(agents_endpoint, "run_agent", fake_run_agent)

    first = client.post("/agent/chat", json={"question": "USB-C cable?"}).json()
    assert first["thread_id"] == "new-thread"
    assert first["trace_id"] == TRACE_ID  # the UI sends it back to /submit_feedback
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


# --- /submit_feedback ----------------------------------------------------------------------------------


def test_submit_feedback(client, monkeypatch):
    calls = []
    monkeypatch.setattr(feedback_endpoint, "submit_feedback", lambda trace_id, **kwargs: calls.append((trace_id, kwargs)))

    payload = {"trace_id": TRACE_ID, "feedback_score": 0, "feedback_text": "wrong price", "thread_id": "t-1"}
    response = client.post("/submit_feedback", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "recorded" and body["request_id"]

    trace_id, kwargs = calls[0]
    assert str(trace_id) == TRACE_ID
    assert kwargs == {
        "feedback_score": 0,
        "feedback_text": "wrong price",
        "feedback_source_type": "api",
        "thread_id": "t-1",
        "request_id": body["request_id"],
    }


@pytest.mark.parametrize(
    "payload",
    [
        {"trace_id": "not-a-uuid", "feedback_score": 1},
        {"trace_id": TRACE_ID, "feedback_score": 5},  # only 0 or 1
        {"trace_id": TRACE_ID},  # neither a score nor a comment
        {"trace_id": TRACE_ID, "feedback_text": "   "},
        {"trace_id": TRACE_ID, "feedback_score": 1, "feedback_text": "x" * 2001},
        {"trace_id": TRACE_ID, "feedback_score": 1, "thread_id": "a b/../c"},
        {"trace_id": TRACE_ID, "feedback_score": 1, "feedback_source_type": "admin"},
    ],
)
def test_submit_feedback_validation(client, payload):
    assert client.post("/submit_feedback", json=payload).status_code == 422


@pytest.mark.parametrize(
    ("error", "status"),
    [(FeedbackUnavailableError("LangSmith is not configured"), 503), (RuntimeError("LangSmith is down"), 502)],
)
def test_submit_feedback_errors(client, monkeypatch, error, status):
    def failing_submit(*args, **kwargs):
        raise error

    monkeypatch.setattr(feedback_endpoint, "submit_feedback", failing_submit)
    assert client.post("/submit_feedback", json={"trace_id": TRACE_ID, "feedback_score": 1}).status_code == status
