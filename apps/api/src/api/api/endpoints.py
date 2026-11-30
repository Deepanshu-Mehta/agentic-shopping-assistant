import logging

from fastapi import APIRouter, HTTPException, Request

from api.agents.rag import rag_pipeline
from api.api.models import RagRequest, RagResponse
from api.llm import MissingAPIKeyError

logger = logging.getLogger(__name__)

rag_router = APIRouter(prefix="/rag", tags=["rag"])


@rag_router.post("/chat", summary="Ask with RAG (one search, one answer)")
def rag(request: Request, payload: RagRequest) -> RagResponse:
    try:
        result = rag_pipeline(
            payload.question,
            payload.top_k,
            # link the trace to the request ID in the logs / response
            langsmith_extra={"metadata": {"request_id": request.state.request_id}},
        )
    except MissingAPIKeyError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("RAG pipeline failed")
        raise HTTPException(status_code=502, detail=f"RAG error: {e}")
    return RagResponse(
        request_id=request.state.request_id,
        answer=result["answer"],
        references=result["references"],
    )
