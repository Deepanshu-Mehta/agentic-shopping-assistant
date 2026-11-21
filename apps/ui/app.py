import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
TOP_K = 5


def rag_chat(question: str, top_k: int = TOP_K) -> str:
    r = httpx.post(
        f"{API_URL}/rag/chat",
        json={"question": question, "top_k": top_k},
        timeout=120,
    )
    if r.is_error:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise RuntimeError(detail)
    return r.json()["answer"]


st.set_page_config(page_title="Product Assistant", initial_sidebar_state="collapsed")
st.title("Product Assistant")
st.caption("Ask about the products in stock. Answers come from the product catalog.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask something..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                reply = rag_chat(prompt) or "(empty response)"
        except Exception as e:
            reply = f"Error: {e}"
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
