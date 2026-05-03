"""
Streamlit frontend for the Academic RAG System.
Run with: streamlit run streamlit_app.py
Talks to FastAPI at API_URL (change if running on a different machine).
"""

import streamlit as st
import requests
import time

# ── Config ────────────────────────────────────────────────────────────────────
API_URL = "http://localhost:8000"   # change to http://192.168.1.X:8000 if needed

# ── Page setup ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Academic RAG",
    page_icon="📚",
    layout="centered",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}

/* Dark background */
.stApp {
    background-color: #0f1117;
    color: #e0e0e0;
}

/* Title */
h1 {
    font-family: 'IBM Plex Mono', monospace !important;
    color: #00ff9d !important;
    letter-spacing: -1px;
    font-size: 2rem !important;
}

h3 {
    font-family: 'IBM Plex Mono', monospace !important;
    color: #00ff9d !important;
    font-size: 1rem !important;
}

/* Answer box */
.answer-box {
    background: #1a1d27;
    border-left: 3px solid #00ff9d;
    border-radius: 4px;
    padding: 1.2rem 1.5rem;
    margin: 1rem 0;
    font-size: 0.95rem;
    line-height: 1.7;
    color: #e0e0e0;
}

/* Source card */
.source-card {
    background: #1a1d27;
    border: 1px solid #2a2d3a;
    border-radius: 4px;
    padding: 0.9rem 1.2rem;
    margin-bottom: 0.6rem;
    font-size: 0.82rem;
    font-family: 'IBM Plex Mono', monospace;
}

.source-header {
    color: #00ff9d;
    font-weight: 600;
    margin-bottom: 0.4rem;
    font-size: 0.78rem;
}

.source-text {
    color: #8a8fa8;
    line-height: 1.5;
    font-size: 0.78rem;
}

.score-badge {
    display: inline-block;
    background: #0f1117;
    border: 1px solid #2a2d3a;
    border-radius: 3px;
    padding: 1px 6px;
    font-size: 0.72rem;
    color: #8a8fa8;
    margin-right: 6px;
}

/* Status dot */
.status-ok   { color: #00ff9d; }
.status-fail { color: #ff4d4d; }

/* Input styling */
.stTextArea textarea {
    background: #1a1d27 !important;
    color: #e0e0e0 !important;
    border: 1px solid #2a2d3a !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
    font-size: 0.9rem !important;
}

/* Button */
.stButton > button {
    background: #00ff9d !important;
    color: #0f1117 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 3px !important;
    padding: 0.5rem 2rem !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.5px;
}

.stButton > button:hover {
    background: #00cc7a !important;
}

/* Slider */
.stSlider label {
    color: #8a8fa8 !important;
    font-size: 0.8rem !important;
}

/* Divider */
hr {
    border-color: #2a2d3a !important;
}

/* Latency tag */
.latency {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    color: #8a8fa8;
    margin-top: 0.3rem;
}
</style>
""", unsafe_allow_html=True)


# ── Health check (sidebar) ────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ System")
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        h = r.json()
        st.markdown(f'<span class="status-ok">● API online</span>', unsafe_allow_html=True)
        idx_status = "✅ ready" if h.get("index_ready") else "⚠️ not built"
        st.markdown(f"**Index:** {idx_status}")
        st.markdown(f"**Model:** `{h.get('ollama_model', 'unknown')}`")
    except Exception:
        st.markdown('<span class="status-fail">● API offline</span>', unsafe_allow_html=True)
        st.warning("Start uvicorn first:\n`uvicorn api:app --host 0.0.0.0 --port 8000`")

    st.markdown("---")
    st.markdown("### 🔧 Settings")
    top_k = st.slider("Top-K sources", min_value=1, max_value=10, value=5)
    max_tokens = st.slider("Max tokens", min_value=64, max_value=512, value=128, step=64)
    api_url_input = st.text_input("API URL", value=API_URL)
    if api_url_input != API_URL:
        API_URL = api_url_input

    st.markdown("---")
    st.markdown("### 📂 Index pipeline")
    st.caption("Run once after adding new PDFs to data/raw/")
    if st.button("▶ Run /index"):
        with st.spinner("Chunking → Embedding → Indexing..."):
            try:
                r = requests.post(f"{API_URL}/index", timeout=300)
                if r.status_code == 200:
                    d = r.json()
                    st.success(f"Done! {d['total_chunks']} chunks indexed.")
                else:
                    st.error(f"Error {r.status_code}: {r.text}")
            except Exception as e:
                st.error(f"Failed: {e}")


# ── Main UI ───────────────────────────────────────────────────────────────────
st.markdown("# 📚 Academic RAG")
st.markdown(
    "<p style='color:#8a8fa8; font-size:0.88rem; margin-top:-0.5rem;'>"
    "Ask questions about your ingested academic PDFs — powered by LLaMA-3 + FAISS + CrossEncoder"
    "</p>",
    unsafe_allow_html=True,
)
st.markdown("---")

query = st.text_area(
    "Your question",
    placeholder="e.g. What is the main contribution of this paper?",
    height=100,
    label_visibility="collapsed",
)

col1, col2 = st.columns([1, 5])
with col1:
    submit = st.button("Ask →")

# ── Query logic ───────────────────────────────────────────────────────────────
if submit:
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Retrieving → Reranking → Generating..."):
            t0 = time.time()
            try:
                response = requests.post(
                    f"{API_URL}/query",
                    json={"query": query.strip(), "top_k": top_k,"max_tokens": max_tokens},
                    timeout=180,
                )
                elapsed = time.time() - t0

                if response.status_code == 200:
                    data = response.json()

                    # Answer
                    st.markdown("### Answer")
                    st.markdown(
                        f'<div class="answer-box">{data["answer"]}</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f'<div class="latency">⏱ {elapsed:.1f}s</div>',
                        unsafe_allow_html=True,
                    )

                    # Sources
                    st.markdown("---")
                    st.markdown("### Sources")
                    for i, src in enumerate(data["sources"], 1):
                        with st.expander(
                            f"[{i}] {src['source_file']}  —  "
                            f"rerank: {src['rerank_score']:.3f}  |  "
                            f"faiss: {src['faiss_score']:.3f}"
                        ):
                            st.markdown(
                                f"**Chunk ID:** `{src['chunk_id']}`"
                            )
                            st.markdown(src["text"])

                else:
                    st.error(f"API error {response.status_code}: {response.text}")

            except requests.exceptions.ConnectionError:
                st.error("Cannot reach API. Is uvicorn running?")
            except requests.exceptions.Timeout:
                st.error("Request timed out. The model may still be generating — try again.")
            except Exception as e:
                st.error(f"Unexpected error: {e}")
