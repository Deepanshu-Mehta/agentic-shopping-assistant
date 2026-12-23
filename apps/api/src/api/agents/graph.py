"""Multi-turn shopping agent (see notebooks/week3/04-Agent-SingleTurn.ipynb and
notebooks/week4/01-MultiTurn-Agent.ipynb).

    START -> intent_router_node --(relevant / mixed)--> agent_node <--> tool_node
                                 \\--(not relevant)--> END     agent_node --(final answer)--> END

The intent router keeps only the product part of the question (other parts get a short note);
the agent answers it with a ReAct loop over the retrieval tool in tools.py.

Conversations are saved in Postgres per thread_id (checkpointer.py): each request sends only the new
question, and the router and agent see the earlier turns, so follow-ups like "which of them is cheaper?" work.

Each turn is one LangSmith trace. The intent router (the first node of every turn) records its trace_id, which
run_agent returns, so the user's feedback on the answer can be attached to it
(api/api/processors/submit_feedback.py).
"""

import logging
import uuid
from operator import add
from typing import Annotated, Any, Dict, List

import instructor
from google import genai
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree
from pydantic import BaseModel, Field

from api.agents.checkpointer import get_checkpointer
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
MAX_HISTORY_TURNS = 5  # earlier turns the router and agent see (keeps the prompt size bounded)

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


# the checkpointer saves this state after every step and loads it again for the next turn of the same thread
class State(BaseModel):
    messages: Annotated[List[Any], add] = []  # the whole conversation: grows across turns
    question_relevant: bool = False
    relevant_query: str = ""  # from the intent router: only the product part of the question
    clarification: str = ""  # from the intent router: note about the parts we don't answer
    # per turn: reset by the intent router at the start of every turn
    iteration: int = 0
    answer: str = ""
    available_tools: List[Dict[str, Any]] = []
    tool_calls: List[ToolCall] = []
    final_answer: bool = False
    # no `add` reducer: each turn replaces the references (with `add` they would pile up across turns)
    references: List[RAGUsedContext] = []
    # LangSmith trace of this turn, set by the intent router; None when tracing is off
    trace_id: str | None = None


# our own classes in the state, allowed to be loaded back from a checkpoint
CHECKPOINT_TYPES = [RAGUsedContext, ToolCall]


# ---------------------------------------------------------------------------
# Conversation helpers: the current turn starts at the last user message, everything before is history
# ---------------------------------------------------------------------------


def is_user_message(message) -> bool:
    if isinstance(message, dict):
        return message.get("role") == "user"
    return isinstance(message, HumanMessage)


def message_text(message) -> str:
    return message["content"] if isinstance(message, dict) else message.text


def current_turn_start(messages: list) -> int:
    """Index of the user message that started the current turn."""
    for i in range(len(messages) - 1, -1, -1):
        if is_user_message(messages[i]):
            return i
    return 0


def recent_turns(messages: list, max_turns: int = MAX_HISTORY_TURNS) -> list:
    """The last max_turns turns of messages, cut at a user message so no turn is split
    (a turn is: question, the agent's tool calls and tool results, answer)."""
    starts = [i for i, message in enumerate(messages) if is_user_message(message)]
    if len(starts) > max_turns:
        return messages[starts[-max_turns]:]
    return messages


def history_for_router(messages: list) -> List[Dict[str, str]]:
    """Earlier questions and final answers (no tool calls or tool results) for the intent router."""
    history = []
    for message in recent_turns(messages):
        if is_user_message(message):
            history.append({"role": "user", "content": message_text(message)})
        elif isinstance(message, AIMessage) and not message.tool_calls and message.text:
            history.append({"role": "assistant", "content": message.text})
    return history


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
def route_user_intent(query: str, history: List[Dict[str, str]]) -> IntentRouterResponse:
    """Split the question into the searchable product part and everything else (one LLM call).

    history: earlier questions and answers of this conversation, to resolve follow-up questions."""
    template = prompt_template_config(INTENT_ROUTER_PROMPT_FILE, INTENT_ROUTER_PROMPT_KEY)
    prompt = template.render(query=query, history=history)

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


# a new turn starts with these values (the checkpointer still has the previous turn's)
TURN_RESET = {
    "iteration": 0,
    "final_answer": False,
    "tool_calls": [],
    "references": [],
    "answer": "",
    "relevant_query": "",
    "clarification": "",
}


def current_trace_id() -> str | None:
    """ID of the LangSmith trace this code runs in: the root run of the current turn (agent_pipeline).
    None when tracing is off, so there is nothing to attach feedback to."""
    run = get_current_run_tree()
    return str(run.trace_id) if run else None


def intent_router_node(state: State) -> dict:
    # first node of every turn: record the turn's trace, so the user's feedback can be attached to it
    trace_id = current_trace_id()
    # the question is the last user message (a dict or a HumanMessage); everything before it is history
    start = current_turn_start(state.messages)
    question = message_text(state.messages[start])
    response = route_user_intent(question, history_for_router(state.messages[:start]))

    if not response.question_relevant:
        # nothing to search: the clarification is the final answer (the graph ends here);
        # save it as the assistant's reply, so the next turn sees it in the history
        return {
            **TURN_RESET,
            "messages": [AIMessage(content=response.answer)],
            "question_relevant": False,
            "clarification": response.answer,
            "answer": response.answer,
            "trace_id": trace_id,
        }

    return {
        **TURN_RESET,
        "question_relevant": True,
        # if the model marks the question relevant but leaves relevant_query empty, use the whole question
        "relevant_query": response.relevant_query.strip() or question,
        "clarification": response.answer,
        "trace_id": trace_id,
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
    """Keep only references whose ID was returned by a tool in this conversation (drops invented IDs)
    and drop duplicates. All turns count, so a follow-up can refer to products found earlier."""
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

    # history (earlier turns, with their tool results), then the current turn: the product part of the
    # question (from the intent router), followed by this turn's tool calls and tool results
    start = current_turn_start(state.messages)
    history = to_llm_messages(recent_turns(state.messages[:start]))
    current_turn = to_llm_messages(state.messages[start + 1 :])
    conversation = history + [{"role": "user", "content": state.relevant_query}] + current_turn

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
        answer = add_clarification(response.answer or NO_ANSWER, state.clarification)
        update["answer"] = answer
        update["references"] = used_references(response.references, state.messages)
        # the history keeps the answer exactly as the user saw it (with the clarification note)
        update["messages"] = [AIMessage(content=answer)]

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


def build_workflow() -> StateGraph:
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

    return workflow


workflow = build_workflow()
_graph = None


def get_graph():
    """The workflow compiled with the Postgres checkpointer (created on the first request)."""
    global _graph
    if _graph is None:
        _graph = workflow.compile(checkpointer=get_checkpointer(CHECKPOINT_TYPES))
    return _graph


def run_agent(question: str, thread_id: str | None = None, metadata: dict | None = None) -> dict:
    """Answer one question in a conversation.

    thread_id: the conversation to continue; None starts a new one (its id is returned).
    Returns {"thread_id", "question", "answer", "references", "question_relevant", "iterations", "trace_id"},
    where each reference has id, description, rating, price and image (same shape as rag_pipeline), and
    trace_id is this turn's LangSmith trace (for user feedback; None when tracing is off)."""
    # fail fast with a clear 400 instead of a provider error (502)
    if not config.GEMINI_API_KEY:
        raise MissingAPIKeyError("GEMINI_API_KEY is not set")

    thread_id = thread_id or uuid.uuid4().hex
    graph = get_graph()

    # only the new question: the checkpointer loads the earlier messages of this thread
    turn_input = {
        "messages": [HumanMessage(content=question)],
        "available_tools": AVAILABLE_TOOLS,
    }
    result = graph.invoke(
        turn_input,
        config={
            "configurable": {"thread_id": thread_id},
            "run_name": "agent_pipeline",
            "tags": ["agent"],
            # LangSmith groups traces with the same thread_id into one conversation
            "metadata": {**(metadata or {}), "thread_id": thread_id},
            # each ReAct round is 2 steps (agent + tools), plus the router
            "recursion_limit": 2 * MAX_ITERATIONS + 5,
        },
    )

    # attach rating, price and image from Qdrant for the product cards
    references = result.get("references", [])
    products = get_products([ref.id for ref in references])

    return {
        "thread_id": thread_id,
        "question": question,
        "answer": result.get("answer") or NO_ANSWER,
        "references": build_references(references, products),
        "question_relevant": result.get("question_relevant", False),
        "iterations": result.get("iteration", 0),
        "trace_id": result.get("trace_id"),
    }
