"""The screen. It only talks to the API, never to Qdrant or the LLM.

Run from the repo folder:
    uv run --group ui streamlit run ui/streamlit_app.py
"""

import os

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")


def call_api(path: str, **kwargs) -> tuple[dict | None, str | None]:
    """POST to the API. Returns (data, None) if it worked, (None, error) if not."""
    try:
        response = httpx.post(f"{API_URL}{path}", timeout=180, **kwargs)
    except httpx.TimeoutException:
        return None, "The API took too long to answer."
    except httpx.HTTPError:
        return None, f"Can't reach the API at {API_URL}. Is it running?"
    if response.is_success:
        return response.json(), None
    try:
        return None, str(response.json()["detail"])
    except (ValueError, KeyError, TypeError):
        return None, f"The API returned an error ({response.status_code})."


def show_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["text"])
        else:
            st.markdown(message["text"])
        if message.get("sources"):
            with st.expander("Pages searched"):
                for source in message["sources"]:
                    st.text(f"{source['filename']}, p. {source['page']}")


st.set_page_config(page_title="Academic RAG", page_icon="📚")
st.title("Ask your lecture slides")

with st.sidebar:
    st.header("Add PDFs")
    with st.form("upload"):
        course = st.text_input("Course")
        files = st.file_uploader("PDFs", type="pdf", accept_multiple_files=True)
        submitted = st.form_submit_button("Add to course")
    if submitted:
        if not course.strip() or not files:
            st.warning("Enter a course and choose at least one PDF.")
        else:
            for file in files:
                with st.spinner(f"Reading {file.name}..."):
                    data, error = call_api(
                        "/documents",
                        data={"course": course.strip()},
                        files={"file": (file.name, file.getvalue(), "application/pdf")},
                    )
                if error:
                    st.error(f"{file.name}: {error}")
                else:
                    st.success(f"{file.name}: {data['chunks']} chunks saved")

# Streamlit reruns this whole file on every click, so the chat is kept here.
if "messages" not in st.session_state:
    st.session_state.messages = []
for message in st.session_state.messages:
    show_message(message)

if question := st.chat_input("Ask a question"):
    asked = {"role": "user", "text": question}
    st.session_state.messages.append(asked)
    show_message(asked)

    with st.spinner("Searching your slides..."):
        data, error = call_api("/ask", json={"question": question})
    if error:
        reply = {"role": "assistant", "text": error, "error": True}
    else:
        reply = {"role": "assistant", "text": data["answer"], "sources": data["sources"]}
    st.session_state.messages.append(reply)
    show_message(reply)
