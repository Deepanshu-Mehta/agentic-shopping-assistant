import logging

from fastapi import APIRouter, HTTPException, Request

from api.agents.graph import run_agent
from api.api.models import AgentRequest, AgentResponse
from api.llm import MissingAPIKeyError

logger = logging.getLogger(__name__)

agent_router = APIRouter(prefix="/agent", tags=["agent"])


@agent_router.post("/chat")
def agent_chat(request: Request, payload: AgentRequest) -> AgentResponse:
    try:
        result = run_agent(
            payload.question,
            # link the trace to the request ID in the logs / response
            metadata={"request_id": request.state.request_id},
        )
    except MissingAPIKeyError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Agent failed")
        raise HTTPException(status_code=502, detail=f"Agent error: {e}")
    return AgentResponse(
        request_id=request.state.request_id,
        answer=result["answer"],
        references=result["references"],
        question_relevant=result["question_relevant"],
        iterations=result["iterations"],
    )
