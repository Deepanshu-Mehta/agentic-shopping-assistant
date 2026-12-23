from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

# conversation IDs: from /agent/chat, or chosen by the client
THREAD_ID_PATTERN = r"^[A-Za-z0-9_.:-]+$"


class RagRequest(BaseModel):
    question: str = Field(
        min_length=1,
        description="The user's question about the products in stock.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="How many of the most similar products to retrieve and give the model as context.",
    )


class RagReference(BaseModel):
    id: str = Field(description="Product ID (parent_asin) the answer is based on.")
    description: str = Field(description="Short description of the product, written by the model.")
    rating: str | float | None = Field(default=None, description="Average customer rating from the catalog.")
    price: str | float | None = Field(default=None, description="Price from the catalog, if known.")
    image: str | None = Field(default=None, description="Product image URL, if known.")


class RagResponse(BaseModel):
    request_id: str = Field(
        description="Unique ID of this request. It also appears in the server logs, so you can trace a response."
    )
    answer: str = Field(
        description="The shopping assistant's answer, based only on the retrieved products."
    )
    references: list[RagReference] = Field(
        default_factory=list,
        description="Products the answer used. Only products that were actually retrieved are included.",
    )


class AgentRequest(BaseModel):
    question: str = Field(
        min_length=1,
        description="The user's question. Parts that are not about products in stock get a short note instead of an answer.",
    )
    thread_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=THREAD_ID_PATTERN,
        description="Conversation to continue (from a previous response). Leave empty to start a new conversation.",
    )


class AgentResponse(RagResponse):
    thread_id: str = Field(
        description="Conversation ID. Send it with the next question to continue this conversation."
    )
    question_relevant: bool = Field(
        description="False if no part of the question was about products in stock; the answer is then a clarification."
    )
    iterations: int = Field(
        description="How many times the agent called the LLM (each call can ask for tool calls)."
    )
    trace_id: str | None = Field(
        default=None,
        description="LangSmith trace of this answer: send it to /submit_feedback to rate the answer. "
        "Empty when tracing is off.",
    )


class FeedbackRequest(BaseModel):
    trace_id: UUID = Field(description="trace_id from the /agent/chat response: the answer being rated.")
    feedback_score: Literal[0, 1] | None = Field(
        default=None,
        description="1 if the answer was helpful (thumbs up), 0 if not (thumbs down). "
        "Leave empty to send only feedback_text.",
    )
    feedback_text: str = Field(
        default="",
        max_length=2000,
        description="Optional comment, e.g. what was wrong with the answer.",
    )
    thread_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=THREAD_ID_PATTERN,
        description="Conversation the answer belongs to; stored with the feedback.",
    )
    feedback_source_type: Literal["api", "model"] = Field(
        default="api",
        description='Who gives the feedback: "api" for people using the app, "model" for an automated judge.',
    )

    @model_validator(mode="after")
    def score_or_text(self) -> "FeedbackRequest":
        if self.feedback_score is None and not self.feedback_text.strip():
            raise ValueError("send feedback_score, feedback_text or both")
        return self


class FeedbackResponse(BaseModel):
    request_id: str = Field(description="Unique ID of this request. It also appears in the server logs.")
    status: Literal["recorded"] = Field(description="The feedback was saved on the answer's LangSmith trace.")
