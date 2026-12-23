"""User feedback on agent answers, stored on the answer's LangSmith trace.

/agent/chat returns the trace_id of each turn (recorded by the intent router, the graph's first node), and
POST /submit_feedback attaches the user's feedback to that trace as two records:

- "thumbs":  score 1 (helpful) or 0 (not helpful)
- "comment": the user's text, in value

Each record has one fixed ID per answer (derived from the trace_id), so a changed vote or a new comment updates
the record instead of adding another, and LangSmith counts each answer's vote once.
"""

import logging
import uuid
from functools import lru_cache
from uuid import UUID

from langsmith import Client
from langsmith.utils import LangSmithNotFoundError, get_api_key, get_tracer_project

logger = logging.getLogger(__name__)

THUMBS_KEY = "thumbs"
COMMENT_KEY = "comment"


class FeedbackUnavailableError(Exception):
    """LangSmith is not configured, so answers have no trace to attach feedback to."""


@lru_cache(maxsize=1)
def get_client() -> Client:
    return Client()


_project_ids: dict[str, UUID] = {}


def tracing_project_id() -> UUID | None:
    """ID of the LangSmith project the traces go to (LANGSMITH_PROJECT). LangSmith wants it with run feedback
    (as session_id); creating feedback without it is deprecated."""
    name = get_tracer_project() or "default"
    if name not in _project_ids:
        try:
            _project_ids[name] = get_client().read_project(project_name=name).id
        except LangSmithNotFoundError:
            # no trace has reached the project yet; feedback is still accepted without the ID
            return None
    return _project_ids[name]


def feedback_id_for(trace_id: UUID | str, key: str) -> UUID:
    """The same answer and key always map to the same feedback record."""
    return uuid.uuid5(UUID(str(trace_id)), key)


def save_feedback(trace_id: UUID | str, key: str, source_type: str, source_info: dict, **fields) -> UUID:
    """Update the answer's record for this key, or create it the first time."""
    feedback_id = feedback_id_for(trace_id, key)
    client = get_client()
    try:
        client.update_feedback(feedback_id, **fields)
    except LangSmithNotFoundError:
        # first feedback of this kind on the answer. Creating with an existing ID is silently ignored by
        # LangSmith, so later changes have to go through update_feedback above.
        client.create_feedback(
            run_id=trace_id,
            session_id=tracing_project_id(),
            key=key,
            feedback_id=feedback_id,
            feedback_source_type=source_type,
            source_info=source_info,
            **fields,
        )
    return feedback_id


def submit_feedback(
    trace_id: UUID | str,
    feedback_score: int | None = None,
    feedback_text: str = "",
    feedback_source_type: str = "api",
    *,
    thread_id: str | None = None,
    request_id: str | None = None,
) -> None:
    """Save the user's vote and/or comment on the answer's trace. Only what was sent is written: a comment
    sent later keeps the vote, and a changed vote keeps the comment."""
    if not get_api_key(None):
        raise FeedbackUnavailableError("Feedback is unavailable: LangSmith is not configured (LANGSMITH_API_KEY)")

    source_info = {"thread_id": thread_id, "request_id": request_id}
    # `is not None`: a thumbs down is 0, which is falsy but still a vote
    if feedback_score is not None:
        save_feedback(trace_id, THUMBS_KEY, feedback_source_type, source_info, score=feedback_score)
    if feedback_text.strip():
        save_feedback(trace_id, COMMENT_KEY, feedback_source_type, source_info, value=feedback_text.strip())
    logger.info("Feedback on trace %s: score=%s, comment=%s", trace_id, feedback_score, bool(feedback_text.strip()))
