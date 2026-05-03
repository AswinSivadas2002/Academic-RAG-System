# Academic RAG System

A fully local, PDF-based Retrieval-Augmented Generation system built for academic documents — research papers, lecture notes, and study materials. Supports both a CLI pipeline and a FastAPI + Streamlit interface.

---

## What it does

- Ingests and chunks academic PDFs
- Embeds chunks with Sentence Transformers (`all-MiniLM-L6-v2`)
- Indexes embeddings using FAISS for fast vector search
- Reranks candidates with a CrossEncoder (`ms-marco-MiniLM-L-6-v2`)
- Generates grounded answers via a local LLM (Ollama + LLaMA 3.2 3B)
- Exposes everything through a REST API (FastAPI) and a browser UI (Streamlit)

No paid APIs. Everything runs locally.

---

## Project Structure

```
Academic-RAG-System/
├── src/
│   ├── ingest.py        # PDF ingestion → documents.json
│   ├── chunking.py      # Token-aware text chunking
│   ├── embed.py         # Embedding generation
│   ├── index.py         # FAISS index creation
│   └── rag_rerank.py    # CLI: end-to-end RAG pipeline with reranking
│
├── data/
│   ├── raw/             # Place your input PDFs here
│   └── artifacts/       # Generated chunks, embeddings, index (git-ignored)
│
├── api.py               # FastAPI server (REST interface)
├── streamlit_app.py     # Streamlit browser UI
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/AswinSivadas2002/Academic-RAG-System.git
cd Academic-RAG-System
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows
.venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Install Ollama and pull the model

```bash
# Install Ollama from https://ollama.com
ollama pull llama3.2:3b
ollama serve
```

> The model choice depends on your system specs. `llama3.2:3b` is the default — swap it in `api.py` / `rag_rerank.py` if needed.

---

## Usage

There are two ways to run the system: **CLI** (manual step-by-step) or **API + UI** (recommended).

---

### Option A — CLI pipeline

Run each step manually from the project root.

**Step 1 — Ingest PDFs**

Place your PDFs in `data/raw/`, then:

```bash
python src/ingest.py
```

**Step 2 — Chunk documents**

```bash
python src/chunking.py
```

**Step 3 — Generate embeddings**

```bash
python src/embed.py
```

**Step 4 — Build FAISS index**

```bash
python src/index.py
```

**Step 5 — Query**

```bash
python src/rag_rerank.py
```

---

### Option B — FastAPI + Streamlit (recommended)

#### Start the API server

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

#### Start the Streamlit UI

In a separate terminal:

```bash
streamlit run streamlit_app.py
```

Open `http://localhost:8501` in your browser.

---

## API Reference

| Method | Endpoint  | Description                                              |
|--------|-----------|----------------------------------------------------------|
| GET    | `/health` | Check API status, index readiness, and active model      |
| POST   | `/ingest` | Upload one or more PDFs (multipart) — saves to `data/raw/` and ingests |
| POST   | `/index`  | Run full pipeline: chunk → embed → build FAISS index     |
| POST   | `/query`  | Ask a question, get a grounded answer with ranked sources |

#### `/query` request body

```json
{
  "query": "What is the main contribution of this paper?",
  "top_k": 5,
  "max_tokens": 128
}
```

> `top_k` controls how many reranked chunks are passed to the LLM (default 5). The retriever always fetches 20 candidates first, then reranks down to `top_k`.
> `max_tokens` controls the maximum length of the generated answer (default 128). Increase for longer, more detailed responses.

#### `/query` response

```json
{
  "query": "...",
  "answer": "...",
  "sources": [
    {
      "chunk_id": "...",
      "source_file": "paper.pdf",
      "rerank_score": 0.912,
      "faiss_score": 0.847,
      "text": "..."
    }
  ]
}
```

---

## Streamlit UI

The UI connects to the FastAPI server and provides:

- A question input box with an **Ask** button
- **Top-K sources slider** (sidebar) — genuinely controls how many reranked chunks are sent to the LLM; the value is passed directly in the `/query` request body
- **Max tokens slider** (sidebar) — controls the maximum length of the generated answer (default 128, max 512); increase for complex questions that need longer responses
- A **Run /index** button to trigger the full indexing pipeline without touching the terminal
- API health status (online/offline, index ready, active model name)
- Expandable source cards showing chunk text, FAISS score, and rerank score
- Configurable API URL for remote deployments

**Known limitations of the UI:**
- The health check confirms the FastAPI server is up and the FAISS index exists, but **does not verify whether Ollama is running**. If Ollama is down, the UI will appear healthy until a query fails with a connection error.
- Ollama cannot be started from the UI — you must run `ollama serve` in a terminal before launching the app.

> To connect to an API running on another machine, update the `API_URL` in the sidebar or change the default in `streamlit_app.py`.

---

## Retrieval Pipeline

```
Query
  │
  ▼
Embed query (all-MiniLM-L6-v2)
  │
  ▼
FAISS search → top-20 candidates
  │
  ▼
CrossEncoder rerank (ms-marco-MiniLM-L-6-v2) → top-5
  │
  ▼
Prompt construction + Ollama (llama3.2:3b)
  │
  ▼
Grounded answer + source citations
```

---

## Limitations

- No hybrid search (BM25 + dense) yet
- Retrieval may favour experiment-heavy sections in long papers
- Designed for small-to-medium document collections
- LLM quality depends on the Ollama model pulled locally

---

## Requirements

- Python 3.9+
- [Ollama](https://ollama.com) running locally
- CUDA-capable GPU recommended for faster embedding (CPU works too)
