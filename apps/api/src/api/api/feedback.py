import logging

from fastapi import APIRouter, HTTPException, Request

from api.api.models import FeedbackRequest, FeedbackResponse
from api.api.processors.submit_feedback import FeedbackUnavailableError, submit_feedback

logger = logging.getLogger(__name__)

feedback_router = APIRouter(tags=["feedback"])


@feedback_router.post(
    "/submit_feedback",
    summary="Rate an agent answer (thumbs up/down and/or a comment), saved on its LangSmith trace",
)
def submit_feedback_endpoint(request: Request, payload: FeedbackRequest) -> FeedbackResponse:
    try:
        submit_feedback(
            payload.trace_id,
            feedback_score=payload.feedback_score,
            feedback_text=payload.feedback_text,
            feedback_source_type=payload.feedback_source_type,
            thread_id=payload.thread_id,
            request_id=request.state.request_id,
        )
    except FeedbackUnavailableError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("Saving feedback failed")
        raise HTTPException(status_code=502, detail=f"Feedback error: {e}")
    return FeedbackResponse(request_id=request.state.request_id, status="recorded")
