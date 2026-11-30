import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
TOP_K = 5

# Agent: intent router + ReAct agent with a retrieval tool (/agent/chat)
# RAG:   one retrieval + one LLM call (/rag/chat)
MODES = {"Agent": "/agent/chat", "RAG": "/rag/chat"}


def ask(question: str, mode: str = "Agent", thread_id: str | None = None, top_k: int = TOP_K) -> dict:
    """Returns {"answer": str, "references": [{id, description, rating, price, image}, ...]},
    plus "thread_id" in Agent mode (send it with the next question to continue the conversation)."""
    if mode == "Agent":
        payload = {"question": question, "thread_id": thread_id}
    else:
        payload = {"question": question, "top_k": top_k}
    r = httpx.post(
        f"{API_URL}{MODES[mode]}",
        json=payload,
        timeout=180,  # the agent can make several LLM and tool calls
    )
    if r.is_error:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise RuntimeError(detail)
    return r.json()


def is_known(value) -> bool:
    return value not in (None, "", "nan", "None")


def show_references(references: list[dict]):
    if not references:
        return
    with st.expander(f"Products used in this answer ({len(references)})", expanded=True):
        for ref in references:
            image_col, text_col = st.columns([1, 4])
            with image_col:
                if is_known(ref.get("image")):
                    st.image(ref["image"], width=80)
            with text_col:
                st.markdown(f"**{ref['description']}**")
                details = [f"ID `{ref['id']}`"]
                if is_known(ref.get("rating")):
                    details.append(f"⭐ {ref['rating']}")
                if is_known(ref.get("price")):
                    details.append(f"${ref['price']}")
                st.caption(" · ".join(details))


st.set_page_config(page_title="Product Assistant", initial_sidebar_state="collapsed")
st.title("Product Assistant")
st.caption("Ask about the products in stock. Answers come from the product catalog.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    # the agent's conversation; the API creates it on the first question
    st.session_state.thread_id = None

with st.sidebar:
    mode = st.radio(
        "Mode",
        list(MODES),
        help="Agent: remembers the conversation, routes the question and searches as many times as it needs. "
        "RAG: one search, one answer, no memory.",
    )
    if st.button("New conversation"):
        st.session_state.messages = []
        st.session_state.thread_id = None
        st.rerun()
    if st.session_state.thread_id:
        st.caption(f"Conversation `{st.session_state.thread_id[:8]}`")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_references(message.get("references", []))

if prompt := st.chat_input("Ask something..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        references = []
        try:
            with st.spinner("Thinking..."):
                result = ask(prompt, mode, st.session_state.thread_id)
            reply = result.get("answer") or "(empty response)"
            if result.get("thread_id"):
                st.session_state.thread_id = result["thread_id"]
            references = result.get("references", [])
        except Exception as e:
            reply = f"Error: {e}"
        st.markdown(reply)
        show_references(references)
    st.session_state.messages.append({"role": "assistant", "content": reply, "references": references})
