# Academic RAG System

Ask questions about your lecture PDFs and get answers that cite the file and page.

Built with LangGraph, Qdrant, FastAPI and Streamlit, traced with Langfuse, and run with Docker Compose.
It can run fully locally with Ollama, or use any OpenAI-compatible LLM.

## How it works

```mermaid
flowchart LR
    B[Browser] --> UI[Streamlit UI]
    UI --> API[FastAPI]
    subgraph G[LangGraph]
        R[retrieve] --> A[generate]
    end
    API --> G
    R --> Q[(Qdrant)]
    A --> L[LLM]
    G -. traces .-> F[Langfuse]
```

**Adding a PDF:** the text of each page is cleaned (repeated headers and duplicate slides are removed), split
into chunks that never cross a page, and stored in Qdrant with its course, filename and page number.

**Asking a question:**

1. `retrieve` searches Qdrant by meaning (dense vectors) and by keyword (BM25), and merges the two rankings.
2. `generate` sends the best five chunks to the LLM, which must answer from them, cite its sources, or reply
   "Not in your documents."

## Run it with Docker

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/) and [Ollama](https://ollama.com).

```bash
git clone https://github.com/AswinSivadas2002/Academic-RAG-System.git
cd Academic-RAG-System
cp .env.example .env
```

Fill in `.env`. For Ollama:

```
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=granite4.1:3b
```

Then download the model and start everything:

```bash
ollama pull granite4.1:3b
docker compose up --build
```

The first build takes a few minutes. Then open:

- **App:** http://localhost:8501. Add a PDF in the sidebar, then ask about it.
- **API docs:** http://localhost:8000/docs

PDFs need selectable text; scanned pages are not supported.

`docker compose down` stops everything and keeps your documents. Adding `-v` deletes them too.

## Settings

Settings come from environment variables, or a `.env` file. See [.env.example](.env.example).

| Variable | Purpose |
|---|---|
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | Which LLM to use |
| `LLM_TEMPERATURE` | Optional; some models reject it |
| `QDRANT_URL` | Defaults to `http://localhost:6333` |
| `API_URL` | Where the UI finds the API; defaults to `http://localhost:8000` |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` | Optional tracing |

`docker-compose.yml` sets `LLM_BASE_URL` to Ollama on your machine. To use a cloud LLM with Compose, change it there.

Without Langfuse keys, the API logs a Langfuse "Authentication error". That is harmless; tracing is just switched off.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/ask` | Ask a question; returns the answer and the pages searched |
| `POST` | `/documents` | Upload a PDF with a course name. The same course and filename replaces the old version |
| `GET` | `/health` | The API is running |
| `GET` | `/ready` | Qdrant is reachable and the search models are loaded |

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is LoRA?"}'
```

If the LLM is unavailable the API returns 502, and if Qdrant is unavailable it returns 503.

## Development

Install [uv](https://docs.astral.sh/uv/), then run each of these in its own terminal:

```bash
docker compose up qdrant
uv run uvicorn app.api:app --reload
uv run --group ui streamlit run ui/streamlit_app.py
```

Run the tests. They use a fake LLM and an in-memory Qdrant, so nothing else needs to be running:

```bash
uv run pytest
```

Load a whole folder of PDFs:

```bash
uv run python -m app.ingest "path/to/folder" --course "Course name"
```

## Project layout

```
app/
  graph/        LangGraph state, nodes and graph
  ingest.py     PDF -> pages -> chunks
  store.py      Qdrant storage and hybrid search
  llm.py        LLM client
  api.py        FastAPI endpoints
  config.py     Settings
ui/             Streamlit screen
tests/
Dockerfile.api, Dockerfile.ui, docker-compose.yml
```

## Known limits

- Each question is answered on its own; follow-up questions are not understood yet.
- Small local models sometimes miss an answer that is in the retrieved text, or cite the wrong page. Check the source.
- Abbreviations can miss: "What is an LLM?" finds weaker slides than "What is a large language model?"

## Roadmap

- [x] 0.1: retrieve and answer with page citations, on Docker Compose
- [ ] Deployment: Kubernetes, Helm, GitLab CI and ArgoCD
- [ ] 0.2: check the evidence, and rewrite the search once if it is weak
- [ ] 0.3: split broad questions into subtopics searched in parallel
- [ ] 0.4: follow-up questions
- [ ] 0.5: streamed answers

## License

[MIT](LICENSE)
