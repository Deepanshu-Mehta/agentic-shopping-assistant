"""Helpers for the LangGraph agent (same as notebooks/week3/utils/utils.py).

Tools:      get_tool_description
Gemini:     LLMToolCall, parse_tool_arguments, to_llm_messages
LangGraph:  format_ai_messages
"""

import ast
import inspect
import json
import textwrap
import uuid
from typing import Any, Callable, Dict, List

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field, field_validator


def _parse_args_section(docstring: str) -> Dict[str, str]:
    """Read the descriptions under a Google-style 'Args:' section."""
    descriptions: Dict[str, str] = {}
    in_args = False
    current = None
    for line in docstring.splitlines():
        stripped = line.strip()
        if stripped in ("Args:", "Arguments:", "Parameters:"):
            in_args = True
            continue
        if not in_args:
            continue
        # another section (Returns:, Raises:, ...) ends the Args block
        if stripped.endswith(":") and " " not in stripped:
            break
        if not stripped:
            continue
        if ":" in stripped:
            name, desc = stripped.split(":", 1)
            current = name.split("(")[0].strip()  # "query (str)" -> "query"
            descriptions[current] = desc.strip()
        elif current:
            descriptions[current] += " " + stripped  # wrapped description line
    return descriptions


def get_tool_description(function: Callable) -> Dict[str, Any]:
    """Describe a Python function as a tool the LLM can call.

    Reads the source with ast to get the name, the docstring, each parameter's
    type hint and default, and the per-parameter text under 'Args:'.
    """
    source = inspect.getsource(function)
    # dedent so methods and functions defined inside a block parse too
    func_def = ast.parse(textwrap.dedent(source)).body[0]
    if not isinstance(func_def, (ast.FunctionDef, ast.AsyncFunctionDef)):
        raise ValueError(f"{function!r} is not a function")

    docstring = ast.get_docstring(func_def) or ""
    arg_docs = _parse_args_section(docstring)
    summary = docstring.split("\n\n")[0].strip()

    # real default values from the live function, so a default like `top_k: int = TOP_K`
    # (a name, not a literal in the source) resolves to its value
    signature = inspect.signature(function)

    parameters: Dict[str, Dict[str, Any]] = {}
    required: List[str] = []
    for arg in func_def.args.args:
        param: Dict[str, Any] = {
            "type": ast.unparse(arg.annotation) if arg.annotation else "Any",
            "description": arg_docs.get(arg.arg, ""),
        }
        default = signature.parameters[arg.arg].default
        if default is inspect.Parameter.empty:
            required.append(arg.arg)
        else:
            param["default"] = default
        parameters[arg.arg] = param

    return {
        "name": func_def.name,
        "description": summary,
        "parameters": parameters,
        "required": required,
        "returns": ast.unparse(func_def.returns) if func_def.returns else "Any",
    }


# ---------------------------------------------------------------------------
# Gemini workarounds (instructor + google-genai)
# ---------------------------------------------------------------------------


def parse_tool_arguments(arguments: str | dict | None) -> Dict[str, Any]:
    """JSON string (from LLMToolCall) or dict -> dict of tool arguments."""
    if not arguments:
        return {}
    if isinstance(arguments, dict):
        return arguments
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError as e:
        raise ValueError(f"Tool arguments are not valid JSON: {arguments!r}") from e
    if not isinstance(parsed, dict):
        raise ValueError(f"Tool arguments must be a JSON object, got: {arguments!r}")
    return parsed


class LLMToolCall(BaseModel):
    """A tool call as the LLM returns it.

    Gemini can't fill a free-form `dict` field (it always sends {}), so the
    arguments come back as a JSON string; parse them with parse_tool_arguments.
    """

    name: str = Field(description="Name of the tool to call")
    arguments: str = Field(
        description='Tool arguments as a JSON object string, e.g. {"query": "...", "vibe": "..."}'
    )

    @field_validator("arguments")
    @classmethod
    def arguments_must_be_json_object(cls, value: str) -> str:
        # invalid JSON fails validation here, so instructor asks the LLM to fix it
        # (with max_retries) instead of the graph crashing later in parse_tool_arguments
        parse_tool_arguments(value)
        return value


def to_llm_messages(messages: list) -> List[Dict[str, str]]:
    """LangGraph messages -> instructor/Gemini messages.

    instructor's Gemini adapter only accepts the roles 'user' and 'model'
    (Gemini's name for the assistant), and has no 'tool' role, so:
      HumanMessage / {"role": "user"}       -> user
      AIMessage / {"role": "assistant"}     -> model (tool calls written into the text)
      ToolMessage                           -> user ("Tool result (name): ...")
    """
    # message.text flattens content to a str (content can also be a list of parts)
    conversation = []
    for message in messages:
        if isinstance(message, dict):  # e.g. {"role": "user", "content": "..."}
            role = "model" if message["role"] == "assistant" else message["role"]
            conversation.append({"role": role, "content": message["content"]})
        elif isinstance(message, HumanMessage):
            conversation.append({"role": "user", "content": message.text})
        elif isinstance(message, AIMessage):
            calls = [
                {"name": c["name"], "arguments": c["args"]} for c in message.tool_calls
            ]
            content = message.text
            if calls:
                content += f"\nTool calls: {json.dumps(calls)}"
            conversation.append({"role": "model", "content": content.strip()})
        elif isinstance(message, ToolMessage):
            conversation.append(
                {
                    "role": "user",
                    "content": f"Tool result ({message.name}): {message.text}",
                }
            )
    return conversation


# ---------------------------------------------------------------------------
# LangGraph
# ---------------------------------------------------------------------------


def format_ai_messages(response) -> AIMessage:
    """Turn a structured LLM response (answer + tool_calls) into a LangGraph AIMessage.

    Expects `response.answer` and optionally `response.tool_calls`, where each
    tool call has `name` and `arguments` (a dict, or a JSON string from LLMToolCall).
    """
    tool_calls = [
        {
            # unique per call, so IDs don't repeat across ReAct rounds
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "name": call.name,
            "args": parse_tool_arguments(call.arguments),
        }
        for call in getattr(response, "tool_calls", None) or []
    ]
    return AIMessage(content=response.answer, tool_calls=tool_calls)
