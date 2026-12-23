import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
TOP_K = 5

# Agent: intent router + ReAct agent with a retrieval tool (/agent/chat)
# RAG:   one retrieval + one LLM call (/rag/chat)
MODES = {"Agent": "/agent/chat", "RAG": "/rag/chat"}


def ask(question: str, mode: str = "Agent", thread_id: str | None = None, top_k: int = TOP_K) -> dict:
    """Returns {"answer": str, "references": [{id, description, rating, price, image}, ...]}, plus in Agent mode
    "thread_id" (send it with the next question to continue the conversation) and "trace_id" (to rate the answer)."""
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


def send_feedback(message: dict, score: int | None = None, text: str = "") -> bool:
    """Save a rating and/or a comment on the answer's LangSmith trace (POST /submit_feedback)."""
    payload = {
        "trace_id": message["trace_id"],
        "feedback_score": score,
        "feedback_text": text,
        "thread_id": message.get("thread_id"),
        "feedback_source_type": "api",
    }
    try:
        httpx.post(f"{API_URL}/submit_feedback", json=payload, timeout=15).raise_for_status()
        return True
    except httpx.HTTPError:
        return False


def on_rating(message: dict):
    # st.feedback("thumbs") stores 0 for 👎 and 1 for 👍: the same values as feedback_score
    score = st.session_state.get(f"rating_{message['trace_id']}")
    if score is None:
        return  # un-selecting keeps the vote already saved
    saved = send_feedback(message, score=score)
    st.session_state.feedback_notice = "Thanks for the feedback!" if saved else "Couldn't save your feedback."


def on_comment(message: dict):
    trace_id = message["trace_id"]
    text = st.session_state.get(f"comment_{trace_id}", "").strip()
    if not text:
        st.session_state.feedback_notice = "Write a comment first."
        return
    # sent with the current rating (if any); a comment alone keeps the vote already saved
    saved = send_feedback(message, score=st.session_state.get(f"rating_{trace_id}"), text=text)
    st.session_state.feedback_notice = "Thanks, your comment was saved." if saved else "Couldn't save your comment."


def show_feedback(message: dict):
    """Thumbs and a comment box under an agent answer (RAG answers and errors have no trace to rate)."""
    trace_id = message.get("trace_id")
    if not trace_id:
        return
    st.feedback("thumbs", key=f"rating_{trace_id}", on_change=on_rating, args=(message,))
    # an expander, not a popover: a popover is fixed on screen and opens downwards, so under the newest answer
    # its Send button ends up behind the chat input; an expander is part of the page and scrolls
    with st.expander("Add a comment"):
        with st.form(f"comment_form_{trace_id}", border=False):
            st.text_area("What was good or wrong in this answer?", key=f"comment_{trace_id}", max_chars=2000)
            st.form_submit_button("Send", on_click=on_comment, args=(message,))


def show_message(message: dict):
    st.markdown(message["content"])
    show_references(message.get("references", []))
    show_feedback(message)


st.set_page_config(page_title="Product Assistant", initial_sidebar_state="collapsed")
st.title("Product Assistant")
st.caption("Ask about the products in stock. Answers come from the product catalog.")

# set by the feedback callbacks, which run before the page is drawn again
if notice := st.session_state.pop("feedback_notice", None):
    st.toast(notice)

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
        show_message(message)

if prompt := st.chat_input("Ask something..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        message = {"role": "assistant", "content": "", "references": []}
        try:
            with st.spinner("Thinking..."):
                result = ask(prompt, mode, st.session_state.thread_id)
            if result.get("thread_id"):
                st.session_state.thread_id = result["thread_id"]
            message.update(
                content=result.get("answer") or "(empty response)",
                references=result.get("references", []),
                # Agent mode: the answer's LangSmith trace and conversation, for the feedback buttons
                trace_id=result.get("trace_id"),
                thread_id=result.get("thread_id"),
            )
        except Exception as e:
            message["content"] = f"Error: {e}"
        show_message(message)
    st.session_state.messages.append(message)
