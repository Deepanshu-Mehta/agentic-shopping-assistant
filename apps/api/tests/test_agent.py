"""Unit tests for the agent's helpers and graph logic. No API keys, network, Qdrant or Postgres needed:
the LLM is replaced by a stub where a node would call it."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import ValidationError

from api.agents import graph
from api.agents.graph import (
    MAX_ITERATIONS,
    NO_ANSWER,
    TURN_RESET,
    AgentResponse,
    State,
    ToolCall,
    current_turn_start,
    history_for_router,
    intent_router_conditional_edges,
    recent_turns,
    tool_router,
    used_references,
)
from api.agents.rag import RAGUsedContext, build_references, process_context
from api.agents.tools import context_ids, get_formatted_item_context
from api.agents.utils.utils import (
    LLMToolCall,
    format_ai_messages,
    get_tool_description,
    parse_tool_arguments,
    to_llm_messages,
)

CONTEXT = {
    "retrieved_context_ids": ["B01", "B02"],
    "retrieved_context": ["USB-C cable 2m", "Wall charger 65W"],
    "retrieved_context_ratings": [4.5, 4.1],
    "retrieved_context_prices": [9.99, None],
    "retrieved_context_images": ["https://img/1.jpg", ""],
}


def tool_result(ids: list[str], call_id: str = "call_1") -> ToolMessage:
    text = "".join(f"- ID : {id}, rating: 4.0, price: $1.00, description: item {id} \n" for id in ids)
    return ToolMessage(text, tool_call_id=call_id, name="get_formatted_item_context")


def turn(n: int) -> list:
    """One full agent turn: question, tool call, tool result, answer."""
    return [
        HumanMessage(f"question {n}"),
        AIMessage("", tool_calls=[{"id": f"c{n}", "name": "get_formatted_item_context", "args": {"query": "x"}}]),
        tool_result([f"B{n:02d}"], f"c{n}"),
        AIMessage(f"answer {n}"),
    ]


# --- tool arguments (Gemini returns them as a JSON string) ------------------------------------------


def test_parse_tool_arguments():
    assert parse_tool_arguments('{"query": "earbuds", "top_k": 3}') == {"query": "earbuds", "top_k": 3}
    assert parse_tool_arguments({"query": "x"}) == {"query": "x"}
    assert parse_tool_arguments("") == {}
    with pytest.raises(ValueError):
        parse_tool_arguments("query: earbuds")
    with pytest.raises(ValueError):
        parse_tool_arguments('["not", "an", "object"]')


def test_llm_tool_call_rejects_invalid_json():
    # instructor sends this validation error back to the LLM to fix (max_retries)
    with pytest.raises(ValidationError):
        LLMToolCall(name="get_formatted_item_context", arguments="query: earbuds")


def test_tool_description_comes_from_signature_and_docstring():
    description = get_tool_description(get_formatted_item_context)
    assert description["name"] == "get_formatted_item_context"
    assert description["required"] == ["query"]
    assert description["parameters"]["top_k"]["default"] == 5
    assert description["parameters"]["query"]["description"]


# --- messages -----------------------------------------------------------------------------------------


def test_to_llm_messages_uses_gemini_roles():
    messages = to_llm_messages(
        [{"role": "user", "content": "hi"}, AIMessage("hello"), *turn(1)[1:3]]
    )
    assert [m["role"] for m in messages] == ["user", "model", "model", "user"]
    assert "Tool calls:" in messages[2]["content"]
    assert messages[3]["content"].startswith("Tool result (get_formatted_item_context)")


def test_format_ai_messages_gives_unique_tool_call_ids():
    response = AgentResponse(
        answer="",
        tool_calls=[LLMToolCall(name="t", arguments='{"query": "a"}'), LLMToolCall(name="t", arguments='{"query": "b"}')],
    )
    ids = [call["id"] for call in format_ai_messages(response).tool_calls]
    ids += [call["id"] for call in format_ai_messages(response).tool_calls]
    assert len(set(ids)) == 4


# --- retrieval output and references ------------------------------------------------------------------


def test_process_context_includes_price_and_ids_round_trip():
    text = process_context(CONTEXT)
    assert "price: $9.99" in text and "price: unknown" in text
    assert context_ids(text) == ["B01", "B02"]


def test_build_references_drops_invented_and_duplicate_ids():
    refs = [
        RAGUsedContext(id="B01", description="cable"),
        RAGUsedContext(id="B99", description="invented"),
        RAGUsedContext(id="B01", description="cable again"),
    ]
    built = build_references(refs, CONTEXT)
    assert [r["id"] for r in built] == ["B01"]
    assert built[0]["price"] == 9.99 and built[0]["image"] == "https://img/1.jpg"


def test_used_references_matches_exact_ids_from_any_turn():
    messages = [*turn(1), HumanMessage("follow-up")]
    refs = [
        RAGUsedContext(id="B01", description="from turn 1"),
        RAGUsedContext(id="B0", description="substring of B01, not retrieved"),
    ]
    assert [r.id for r in used_references(refs, messages)] == ["B01"]


# --- multi-turn history ---------------------------------------------------------------------------------


def test_current_turn_starts_at_last_user_message():
    messages = [*turn(1), HumanMessage("question 2"), AIMessage("", tool_calls=[])]
    assert current_turn_start(messages) == 4


def test_recent_turns_keeps_whole_turns():
    messages = [m for n in range(8) for m in turn(n)]
    kept = recent_turns(messages, max_turns=5)
    assert kept[0].content == "question 3"
    assert sum(isinstance(m, HumanMessage) for m in kept) == 5


def test_router_history_has_only_questions_and_answers():
    history = history_for_router(turn(1))
    assert history == [{"role": "user", "content": "question 1"}, {"role": "assistant", "content": "answer 1"}]


# --- routing ----------------------------------------------------------------------------------------------


def test_routers():
    assert intent_router_conditional_edges(State(question_relevant=True)) == "agent_node"
    assert intent_router_conditional_edges(State(question_relevant=False)) == "end"
    assert tool_router(State(tool_calls=[ToolCall(name="t", arguments={})])) == "tools"
    assert tool_router(State(final_answer=True)) == "end"
    assert tool_router(State()) == "end"


def test_intent_router_node_resets_the_turn(monkeypatch):
    from api.agents.graph import IntentRouterResponse

    monkeypatch.setattr(
        graph,
        "route_user_intent",
        lambda query, history: IntentRouterResponse(question_relevant=False, relevant_query="", answer="What do you need?"),
    )
    state = State(messages=[*turn(1), HumanMessage("which one?")], iteration=3, final_answer=True)
    update = graph.intent_router_node(state)
    assert {k: update[k] for k in ("iteration", "final_answer", "references")} == {
        "iteration": 0,
        "final_answer": False,
        "references": [],
    }
    assert set(TURN_RESET) <= set(update)
    # a clarification is saved as the assistant's reply, so the next turn sees it
    assert update["messages"][0].content == "What do you need?"


# --- agent node (LLM stubbed) --------------------------------------------------------------------------------


def stub_llm(monkeypatch, response: AgentResponse):
    monkeypatch.setattr(graph, "call_agent_llm", lambda prompt, conversation: response)


def test_agent_node_asks_for_tools(monkeypatch):
    stub_llm(monkeypatch, AgentResponse(answer="", tool_calls=[LLMToolCall(name="get_formatted_item_context", arguments='{"query": "earbuds"}')]))
    update = graph.agent_node(State(messages=[HumanMessage("earbuds?")], relevant_query="earbuds"))
    assert update["final_answer"] is False
    assert update["tool_calls"][0].arguments == {"query": "earbuds"}
    assert "references" not in update


def test_agent_node_final_answer_adds_note_and_checks_references(monkeypatch):
    stub_llm(
        monkeypatch,
        AgentResponse(
            answer="Try B01.",
            references=[RAGUsedContext(id="B01", description="cable"), RAGUsedContext(id="B77", description="invented")],
        ),
    )
    state = State(messages=[*turn(1)[:3]], relevant_query="cable", clarification="I can't tell jokes.")
    update = graph.agent_node(state)
    assert update["final_answer"] is True
    assert update["answer"] == "Try B01.\n\nI can't tell jokes."
    assert [r.id for r in update["references"]] == ["B01"]
    # the saved reply is the answer as the user saw it
    assert update["messages"][0].content == update["answer"]


def test_agent_node_stops_at_the_iteration_cap(monkeypatch):
    # the LLM still wants tools on its last allowed call: they are dropped and the fallback answer is used
    stub_llm(monkeypatch, AgentResponse(answer="", tool_calls=[LLMToolCall(name="t", arguments="{}")]))
    update = graph.agent_node(State(messages=[HumanMessage("q")], relevant_query="q", iteration=MAX_ITERATIONS - 1))
    assert update["final_answer"] is True and update["tool_calls"] == []
    assert update["answer"] == NO_ANSWER
