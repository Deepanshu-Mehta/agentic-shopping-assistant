import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
TOP_K = 5

# Agent: intent router + ReAct agent with a retrieval tool (/agent/chat)
# RAG:   one retrieval + one LLM call (/rag/chat)
MODES = {"Agent": "/agent/chat", "RAG": "/rag/chat"}


def ask(question: str, mode: str = "Agent", top_k: int = TOP_K) -> dict:
    """Returns {"answer": str, "references": [{id, description, rating, price, image}, ...]}."""
    payload = {"question": question} if mode == "Agent" else {"question": question, "top_k": top_k}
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

with st.sidebar:
    mode = st.radio(
        "Mode",
        list(MODES),
        help="Agent: routes the question and searches as many times as it needs. RAG: one search, one answer.",
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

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
                result = ask(prompt, mode)
            reply = result.get("answer") or "(empty response)"
            references = result.get("references", [])
        except Exception as e:
            reply = f"Error: {e}"
        st.markdown(reply)
        show_references(references)
    st.session_state.messages.append({"role": "assistant", "content": reply, "references": references})
