import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from api.agents.checkpointer import close_checkpointer
from api.api.agents import agent_router
from api.api.endpoints import rag_router
from api.api.feedback import feedback_router
from api.api.middlewares import log_requests
from api.llm import MODELS, MissingAPIKeyError, run_llm
from api.schemas import ChatRequest, ChatResponse, ModelsResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    # the agent's Postgres pool is opened on the first /agent/chat request
    close_checkpointer()


app = FastAPI(
    title="Product Assistant API",
    description=(
        "Shopping assistant over an Amazon Electronics catalog. "
        "`/agent/chat`: multi-turn LangGraph agent (intent router + ReAct tool use, conversations saved per `thread_id`). "
        "`/submit_feedback`: rate an agent answer; saved on its LangSmith trace. "
        "`/rag/chat`: single-shot RAG (hybrid search + rerank + Gemini). "
        "`/chat`: plain LLM chat over OpenAI, Groq or Gemini."
    ),
    version="0.1.0",
    lifespan=lifespan,
)
app.middleware("http")(log_requests)
app.include_router(rag_router)
app.include_router(agent_router)
app.include_router(feedback_router)


@app.get("/health", tags=["system"], summary="Liveness check")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/models", tags=["llm"], summary="Available providers and models")
def models() -> ModelsResponse:
    return ModelsResponse(models=MODELS)


@app.post("/chat", tags=["llm"], summary="Chat with an LLM (OpenAI, Groq or Gemini)")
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
