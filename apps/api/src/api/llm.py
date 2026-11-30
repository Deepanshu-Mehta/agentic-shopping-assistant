"""Provider-specific LLM calls. No web framework code lives here."""

from typing import cast

from google import genai
from google.genai import types
from groq import Groq
from groq.types.chat import ChatCompletionMessageParam as GroqMessage
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam as OpenAIMessage

from api.core.config import config
from api.schemas import Message, Provider

MODELS: dict[str, list[str]] = {
    "OpenAI": ["gpt-5-nano", "gpt-5-mini"],
    "Groq": ["openai/gpt-oss-20b", "openai/gpt-oss-120b"],
    "Gemini": ["gemini-3.5-flash"],
}


class MissingAPIKeyError(Exception):
    pass


def _require(key: str | None, name: str) -> str:
    if not key:
        raise MissingAPIKeyError(f"{name} is not set")
    return key


def _gemini(model_name: str, messages: list[Message], max_tokens: int) -> str:
    client = genai.Client(api_key=_require(config.GEMINI_API_KEY, "GEMINI_API_KEY"))
    system = "\n".join(m.content for m in messages if m.role == "system")
    contents = [
        types.Content(
            role="model" if m.role == "assistant" else "user",
            parts=[types.Part(text=m.content)],
        )
        for m in messages
        if m.role != "system"
    ]
    response = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system or None,
            max_output_tokens=max_tokens,
        ),
    )
    return response.text or ""


def _groq(model_name: str, messages: list[Message], max_tokens: int) -> str:
    client = Groq(api_key=_require(config.GROQ_API_KEY, "GROQ_API_KEY"))
    response = client.chat.completions.create(
        model=model_name,
        messages=cast(list[GroqMessage], [m.model_dump() for m in messages]),
        max_completion_tokens=max_tokens,
    )
    return response.choices[0].message.content or ""


def _openai(model_name: str, messages: list[Message], max_tokens: int) -> str:
    client = OpenAI(api_key=_require(config.OPENAI_API_KEY, "OPENAI_API_KEY"))
    response = client.chat.completions.create(
        model=model_name,
        messages=cast(list[OpenAIMessage], [m.model_dump() for m in messages]),
        max_completion_tokens=max_tokens,
        reasoning_effort="minimal",
    )
    return response.choices[0].message.content or ""


_PROVIDERS = {"OpenAI": _openai, "Groq": _groq, "Gemini": _gemini}


def run_llm(
    provider: Provider, model_name: str, messages: list[Message], max_tokens: int = 500
) -> str:
    return _PROVIDERS[provider](model_name, messages, max_tokens)
