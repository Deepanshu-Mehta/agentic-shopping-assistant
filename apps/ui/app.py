import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
SYSTEM_PROMPT = {"role": "system", "content": "You are a helpful assistant"}


@st.cache_data(ttl=60)
def fetch_models() -> dict[str, list[str]]:
    r = httpx.get(f"{API_URL}/models", timeout=10)
    r.raise_for_status()
    return r.json()["models"]


def chat(provider: str, model_name: str, messages: list[dict], max_tokens: int) -> str:
    r = httpx.post(
        f"{API_URL}/chat",
        json={
            "provider": provider,
            "model_name": model_name,
            "messages": messages,
            "max_tokens": max_tokens,
        },
        timeout=120,
    )
    if r.is_error:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise RuntimeError(detail)
    return r.json()["message"]


st.set_page_config(page_title="LLM Chat")

try:
    models = fetch_models()
except httpx.HTTPError as e:
    st.error(f"Cannot reach API at {API_URL}: {e}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.title("Settings")
    provider = st.selectbox("Provider", list(models))
    model_name = st.selectbox("Model", models[provider])
    max_tokens = st.slider("Max tokens", 100, 4000, 1000, step=100)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

st.title("LLM Chat")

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
                reply = chat(
                    provider,
                    model_name,
                    [SYSTEM_PROMPT] + st.session_state.messages,
                    max_tokens,
                ) or "(empty response)"
        except Exception as e:
            reply = f"Error: {e}"
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
