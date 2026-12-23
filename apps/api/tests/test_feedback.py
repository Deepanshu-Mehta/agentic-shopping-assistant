"""Feedback on LangSmith traces. No LangSmith calls: the client is replaced by a stub."""

from types import SimpleNamespace
from uuid import UUID

import pytest
from langsmith.utils import LangSmithNotFoundError

from api.api.processors import submit_feedback as feedback
from api.api.processors.submit_feedback import (
    COMMENT_KEY,
    THUMBS_KEY,
    FeedbackUnavailableError,
    feedback_id_for,
    submit_feedback,
)

TRACE_ID = UUID("019c2f4e-8a7b-7c3d-9e1f-2a3b4c5d6e7f")
PROJECT_ID = UUID("f104dee8-178c-4cc9-b082-9e8e5436cf86")


class FakeClient:
    """Keeps feedback records by ID; update_feedback fails with not-found until a record exists."""

    def __init__(self):
        self.records: dict[UUID, dict] = {}
        self.calls: list[str] = []

    def update_feedback(self, feedback_id, **fields):
        self.calls.append("update")
        if feedback_id not in self.records:
            raise LangSmithNotFoundError("feedback not found")
        self.records[feedback_id].update(fields)

    def create_feedback(self, **kwargs):
        self.calls.append("create")
        self.records[kwargs["feedback_id"]] = dict(kwargs)

    def read_project(self, project_name):
        self.calls.append(f"read_project {project_name}")
        if project_name != "ai-eng":
            raise LangSmithNotFoundError("project not found")
        return SimpleNamespace(id=PROJECT_ID)

    def record(self, key):
        return self.records.get(feedback_id_for(TRACE_ID, key))


@pytest.fixture
def client(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(feedback, "get_client", lambda: fake)
    monkeypatch.setattr(feedback, "get_api_key", lambda api_key: "test-key")
    monkeypatch.setattr(feedback, "get_tracer_project", lambda: "ai-eng")
    monkeypatch.setattr(feedback, "_project_ids", {})
    return fake


def test_thumbs_down_is_saved(client):
    # 0 is falsy: a check like `if feedback_score:` would drop every negative vote
    submit_feedback(TRACE_ID, feedback_score=0)
    thumbs = client.record(THUMBS_KEY)
    assert thumbs["score"] == 0 and thumbs["run_id"] == TRACE_ID and thumbs["key"] == THUMBS_KEY
    assert thumbs["session_id"] == PROJECT_ID  # the run's project: creating feedback without it is deprecated
    assert client.record(COMMENT_KEY) is None  # no comment sent, none written


def test_vote_and_comment_are_two_records_with_source_info(client):
    submit_feedback(TRACE_ID, 1, "  great answer  ", thread_id="t-1", request_id="r-1")
    assert client.record(THUMBS_KEY)["score"] == 1
    comment = client.record(COMMENT_KEY)
    assert comment["value"] == "great answer" and comment["key"] == COMMENT_KEY
    assert comment["source_info"] == {"thread_id": "t-1", "request_id": "r-1"}


def test_changes_update_the_same_records(client):
    submit_feedback(TRACE_ID, feedback_score=1, feedback_text="great")
    submit_feedback(TRACE_ID, feedback_score=0)  # changed vote: the comment stays
    submit_feedback(TRACE_ID, feedback_text="the price was wrong")  # new comment: the vote stays

    assert len(client.records) == 2  # one thumbs and one comment record, not five
    assert client.record(THUMBS_KEY)["score"] == 0
    assert client.record(COMMENT_KEY)["value"] == "the price was wrong"


def test_project_id_is_looked_up_once_and_optional(client, monkeypatch):
    submit_feedback(TRACE_ID, feedback_score=1, feedback_text="ok")
    assert client.calls.count("read_project ai-eng") == 1  # cached

    monkeypatch.setattr(feedback, "get_tracer_project", lambda: "brand-new-project")
    other = UUID("019c2f4e-1111-7000-8000-000000000000")
    submit_feedback(other, feedback_score=1)  # no trace in the project yet: feedback still goes through
    assert client.records[feedback_id_for(other, THUMBS_KEY)]["session_id"] is None


def test_one_record_per_answer_and_key():
    other = UUID("019c2f4e-0000-7000-8000-000000000000")
    assert feedback_id_for(TRACE_ID, THUMBS_KEY) == feedback_id_for(str(TRACE_ID), THUMBS_KEY)
    assert len({feedback_id_for(TRACE_ID, THUMBS_KEY), feedback_id_for(TRACE_ID, COMMENT_KEY),
                feedback_id_for(other, THUMBS_KEY)}) == 3


def test_unavailable_without_langsmith(client, monkeypatch):
    monkeypatch.setattr(feedback, "get_api_key", lambda api_key: None)
    with pytest.raises(FeedbackUnavailableError):
        submit_feedback(TRACE_ID, feedback_score=1)
    assert client.calls == []
