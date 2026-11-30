import logging

from fastapi import FastAPI, HTTPException

from api.api.agents import agent_router
from api.api.endpoints import rag_router
from api.api.middlewares import log_requests
from api.llm import MODELS, MissingAPIKeyError, run_llm
from api.schemas import ChatRequest, ChatResponse, ModelsResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="LLM API")
app.middleware("http")(log_requests)
app.include_router(rag_router)
app.include_router(agent_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/models")
def models() -> ModelsResponse:
    return ModelsResponse(models=MODELS)


@app.post("/chat")
def chat(payload: ChatRequest) -> ChatResponse:
    try:
        result = run_llm(
            payload.provider, payload.model_name, payload.messages, payload.max_tokens
        )
    except MissingAPIKeyError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("LLM call failed")
        raise HTTPException(status_code=502, detail=f"{payload.provider} error: {e}")
    return ChatResponse(message=result)
