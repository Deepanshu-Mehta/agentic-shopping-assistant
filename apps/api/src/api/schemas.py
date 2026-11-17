from typing import Literal

from pydantic import BaseModel, Field

Provider = Literal["OpenAI", "Groq", "Gemini"]


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    provider: Provider
    model_name: str
    messages: list[Message] = Field(min_length=1)
    max_tokens: int = Field(default=500, ge=1, le=8000)


class ChatResponse(BaseModel):
    message: str


class ModelsResponse(BaseModel):
    models: dict[str, list[str]]
