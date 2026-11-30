"""Single-turn shopping agent (see notebooks/week3/04-Agent-SingleTurn.ipynb).

    START -> intent_router_node --(relevant / mixed)--> agent_node <--> tool_node
                                 \\--(not relevant)--> END     agent_node --(final answer)--> END

The intent router keeps only the product part of the question (other parts get a short note);
the agent answers it with a ReAct loop over the retrieval tool in tools.py.
"""

import logging
from operator import add
from typing import Annotated, Any, Dict, List

import instructor
from google import genai
from langchain_core.messages import ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree
from pydantic import BaseModel, Field

from api.agents.rag import RAGUsedContext, build_references
from api.agents.tools import TOOLS, context_ids, get_products
from api.agents.utils.prompt_management import prompt_metadata, prompt_template_config
from api.agents.utils.utils import (
    LLMToolCall,
    format_ai_messages,
    get_tool_description,
    parse_tool_arguments,
    to_llm_messages,
)
from api.core.config import config
from api.llm import MissingAPIKeyError

logger = logging.getLogger(__name__)

INTENT_ROUTER_PROMPT_FILE = "intent_router.yaml"  # in agents/prompts/
INTENT_ROUTER_PROMPT_KEY = "intent_router"
AGENT_PROMPT_FILE = "agent.yaml"
AGENT_PROMPT_KEY = "agent"

MAX_ITERATIONS = 4  # safety stop: at most this many agent LLM calls per question

# shown if the agent runs out of iterations before it has an answer
NO_ANSWER = "Sorry, I couldn't find enough information about the available products to answer that."

# the tools the agent may call, described for the LLM (name, docstring, parameters)
AVAILABLE_TOOLS = [get_tool_description(tool) for tool in TOOLS]


# ---------------------------------------------------------------------------
# State and structured outputs
# ---------------------------------------------------------------------------


class ToolCall(BaseModel):
    name: str
    arguments: dict


# what the agent LLM returns each turn; tool_calls use LLMToolCall (arguments as a JSON string),
# because Gemini can't fill a free-form dict
class AgentResponse(BaseModel):
    answer: str = Field(description="Answer to the question.")
    references: List[RAGUsedContext] = Field(
        default_factory=list, description="List of items used to answer the question."
    )
    final_answer: bool = False
    tool_calls: List[LLMToolCall] = Field(default_factory=list)


class IntentRouterResponse(BaseModel):
    question_relevant: bool = Field(
        description="True if ANY part of the question is about products in stock and specific enough to search for"
    )
    relevant_query: str = Field(
        description="Only the product-related part of the question, rewritten as a standalone request. Empty if question_relevant is false"
    )
    answer: str = Field(
        description="Short reply about the parts that are not about products in stock, or one clarifying question. Empty if the whole question is relevant"
    )


class State(BaseModel):
    messages: Annotated[List[Any], add] = []
    question_relevant: bool = False
    relevant_query: str = ""  # from the intent router: only the product part of the question
    clarification: str = ""  # from the intent router: note about the parts we don't answer
    iteration: int = 0
    answer: str = ""
    available_tools: List[Dict[str, Any]] = []
    tool_calls: List[ToolCall] = []
    final_answer: bool = False
    references: Annotated[List[RAGUsedContext], add] = []


# ---------------------------------------------------------------------------
# LLM calls
# ---------------------------------------------------------------------------


def structured_llm_call(prompt: str, response_model, conversation: list | None = None, max_retries: int = 1):
    """Gemini call through instructor; returns the validated response_model.

    Records token usage on the current LangSmith run (tokens / cost columns), same as generate_ans."""
    client = instructor.from_genai(
        genai.Client(api_key=config.GEMINI_API_KEY),
        mode=instructor.Mode.GENAI_TOOLS,
    )
    # Gemini needs at least one user message; with a conversation the prompt is the system instruction
    messages: List[Any] = (
        [{"role": "system", "content": prompt}, *conversation]
        if conversation
        else [{"role": "user", "content": prompt}]
    )
    response, raw_response = client.chat.completions.create_with_completion(
        model=config.GENERATION_MODEL,
        response_model=response_model,
        messages=messages,
        # invalid output (e.g. tool arguments that are not a JSON object) is sent back to the LLM to fix
        max_retries=max_retries,
    )

    usage = raw_response.usage_metadata
    run = get_current_run_tree()
    if run and usage:
        thoughts = usage.thoughts_token_count or 0
        run.set(
            usage_metadata={
                "input_tokens": usage.prompt_token_count or 0,
                "output_tokens": (usage.candidates_token_count or 0) + thoughts,
                "total_tokens": usage.total_token_count or 0,
                "output_token_details": {"reasoning": thoughts},
            }
        )
    return response


def add_prompt_metadata(yaml_file: str, prompt_key: str):
    """Record which prompt version was used on the current LangSmith run (same as build_prompt)."""
    run = get_current_run_tree()
    if run:
        metadata = prompt_metadata(yaml_file)
        run.add_metadata(
            {
                "prompt_file": yaml_file,
                "prompt_key": prompt_key,
                "prompt_name": metadata.get("name"),
                "prompt_version": metadata.get("version"),
            }
        )


# ---------------------------------------------------------------------------
# Intent router
# ---------------------------------------------------------------------------


@traceable(
    run_type="llm",
    name="route_user_intent",
    metadata={"ls_provider": "google_genai", "ls_model_name": config.GENERATION_MODEL},
)
def route_user_intent(query: str) -> IntentRouterResponse:
    """Split the question into the searchable product part and everything else (one LLM call)."""
    template = prompt_template_config(INTENT_ROUTER_PROMPT_FILE, INTENT_ROUTER_PROMPT_KEY)
    prompt = template.render(query=query)

    response = structured_llm_call(prompt, IntentRouterResponse)

    add_prompt_metadata(INTENT_ROUTER_PROMPT_FILE, INTENT_ROUTER_PROMPT_KEY)
    run = get_current_run_tree()
    if run:
        run.add_metadata(
            {
                "question_relevant": response.question_relevant,
                "mixed_question": response.question_relevant and bool(response.answer),
            }
        )
    return response


def intent_router_node(state: State) -> dict:
    # single turn: the question is the last user message (a dict or a HumanMessage)
    last_message = state.messages[-1]
    question = last_message["content"] if isinstance(last_message, dict) else last_message.text
    response = route_user_intent(question)

    if not response.question_relevant:
        # nothing to search: the clarification is the final answer (the graph ends here)
        return {
            "question_relevant": False,
            "clarification": response.answer,
            "answer": response.answer,
        }

    return {
        "question_relevant": True,
        # if the model marks the question relevant but leaves relevant_query empty, use the whole question
        "relevant_query": response.relevant_query.strip() or question,
        "clarification": response.answer,
    }


def intent_router_conditional_edges(state: State) -> str:
    """After the intent router: search if any part is about products, otherwise end with the clarification."""
    if state.question_relevant:
        return "agent_node"
    return "end"


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


def add_clarification(answer: str, clarification: str) -> str:
    """Append the router's note about the parts of a mixed question we don't answer."""
    return f"{answer}\n\n{clarification}" if clarification else answer


def used_references(references: List[RAGUsedContext], messages: list) -> List[RAGUsedContext]:
    """Keep only references whose ID was returned by a tool (drops invented IDs) and drop duplicates."""
    retrieved_ids = {id for m in messages if isinstance(m, ToolMessage) for id in context_ids(m.text)}
    used, seen = [], set()
    for ref in references:
        if ref.id in retrieved_ids and ref.id not in seen:
            seen.add(ref.id)
            used.append(ref)
    return used


@traceable(
    run_type="llm",
    name="agent_llm",
    metadata={"ls_provider": "google_genai", "ls_model_name": config.GENERATION_MODEL},
)
def call_agent_llm(prompt: str, conversation: list) -> AgentResponse:
    response = structured_llm_call(prompt, AgentResponse, conversation, max_retries=2)
    add_prompt_metadata(AGENT_PROMPT_FILE, AGENT_PROMPT_KEY)
    return response


def agent_node(state: State) -> dict:
    template = prompt_template_config(AGENT_PROMPT_FILE, AGENT_PROMPT_KEY)
    prompt = template.render(available_tools=state.available_tools)

    # single turn: the agent sees only the product part of the question (from the intent router),
    # followed by its own tool calls and the tool results
    conversation = [{"role": "user", "content": state.relevant_query}] + to_llm_messages(state.messages[1:])

    response = call_agent_llm(prompt, conversation)

    iteration = state.iteration + 1

    # out of iterations: the tools can't run again, so stop asking for them and answer with what we have
    if response.tool_calls and iteration >= MAX_ITERATIONS:
        response = response.model_copy(update={"tool_calls": []})

    tool_calls = [ToolCall(name=c.name, arguments=parse_tool_arguments(c.arguments)) for c in response.tool_calls]

    # tool calls always win over final_answer, and no tool calls means the graph ends,
    # so treat that as the final answer even if the model forgot to set final_answer
    final_answer = not tool_calls

    update = {
        "messages": [format_ai_messages(response)],  # AIMessage with the tool calls, for the ToolNode
        "tool_calls": tool_calls,
        "iteration": iteration,
        "final_answer": final_answer,
        "answer": response.answer,
    }

    if final_answer:
        update["answer"] = add_clarification(response.answer or NO_ANSWER, state.clarification)
        update["references"] = used_references(response.references, state.messages)

    return update


def tool_router(state: State) -> str:
    """After the agent: run the tools it asked for, or finish.

    agent_node already enforces MAX_ITERATIONS (it drops tool calls on its last iteration),
    so tool_calls is empty whenever final_answer is True."""
    if not state.final_answer and state.tool_calls:
        return "tools"
    return "end"


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------


def build_graph():
    workflow = StateGraph(State)

    workflow.add_node("intent_router_node", intent_router_node)
    workflow.add_node("agent_node", agent_node)
    # ToolNode runs the tool calls in the last AIMessage of state.messages
    # and appends one ToolMessage per call
    workflow.add_node("tool_node", ToolNode(TOOLS))

    workflow.add_edge(START, "intent_router_node")
    # relevant / mixed -> agent, not relevant -> end with the clarification
    workflow.add_conditional_edges(
        "intent_router_node",
        intent_router_conditional_edges,
        {"agent_node": "agent_node", "end": END},
    )
    # after the agent: run the tools, or finish
    workflow.add_conditional_edges(
        "agent_node",
        tool_router,
        {"tools": "tool_node", "end": END},
    )
    # after the tools: back to the agent with the results (ReAct loop)
    workflow.add_edge("tool_node", "agent_node")

    return workflow.compile()


graph = build_graph()


def run_agent(question: str, metadata: dict | None = None) -> dict:
    """Answer one question with the agent graph.

    Returns {"question", "answer", "references", "question_relevant", "iterations"}, where each
    reference has id, description, rating, price and image (same shape as rag_pipeline)."""
    # fail fast with a clear 400 instead of a provider error (502)
    if not config.GEMINI_API_KEY:
        raise MissingAPIKeyError("GEMINI_API_KEY is not set")

    initial_state = State(
        messages=[{"role": "user", "content": question}],
        available_tools=AVAILABLE_TOOLS,
    )
    result = graph.invoke(
        initial_state,
        config={
            "run_name": "agent_pipeline",
            "tags": ["agent"],
            "metadata": metadata or {},
            # each ReAct round is 2 steps (agent + tools), plus the router
            "recursion_limit": 2 * MAX_ITERATIONS + 5,
        },
    )

    # attach rating, price and image from Qdrant for the product cards
    references = result.get("references", [])
    products = get_products([ref.id for ref in references])

    return {
        "question": question,
        "answer": result.get("answer") or NO_ANSWER,
        "references": build_references(references, products),
        "question_relevant": result.get("question_relevant", False),
        "iterations": result.get("iteration", 0),
    }
