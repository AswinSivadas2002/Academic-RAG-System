"""
FastAPI wrapper for the Academic RAG System.

Endpoints:
  POST /ingest     - Ingest all PDFs from data/raw/
  POST /index      - Chunk → Embed → Build FAISS index (full pipeline)
  POST /query      - Ask a question, get a grounded answer with sources
  GET  /health     - Health check
"""

import os
import json
import tempfile
import shutil
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import faiss
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer, CrossEncoder

import sys
sys.path.append(str(Path(__file__).parent / "src"))

from ingest import ingest_pdfs
from chunking import chunk_documents
from embed import embed_chunks
from index import build_index

# ── Config (mirrors your existing config values) 
ARTIFACTS_DIR   = Path("data/artifacts")
RAW_DIR         = Path("data/raw")
CHUNKS_FILE     = ARTIFACTS_DIR / "chunks.json"
INDEX_FILE      = ARTIFACTS_DIR / "faiss_index.index"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL  = "cross-encoder/ms-marco-MiniLM-L-6-v2"

FAISS_TOP_K     = 20
FINAL_TOP_K     = 5
OLLAMA_URL      = "http://localhost:11434/api/generate"
OLLAMA_MODEL    = "llama3.2:3b"

# ── Load models once at startup ───────────────────────────────────────────────
print("Loading embedding model...")
embedder = SentenceTransformer(EMBEDDING_MODEL)

print("Loading reranker model...")
reranker = CrossEncoder(RERANKER_MODEL)

# Lazy-loaded index and chunks (populated after /index is called)
_faiss_index = None
_chunks: List[Dict] = []


def _load_index_and_chunks():
    """Load FAISS index and chunks from disk into memory."""
    global _faiss_index, _chunks
    if not INDEX_FILE.exists():
        raise HTTPException(
            status_code=503,
            detail="FAISS index not found. Call POST /index first."
        )
    if not CHUNKS_FILE.exists():
        raise HTTPException(
            status_code=503,
            detail="Chunks file not found. Call POST /index first."
        )
    _faiss_index = faiss.read_index(str(INDEX_FILE))
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        _chunks = json.load(f)
    print(f"Loaded index ({_faiss_index.ntotal} vectors) and {len(_chunks)} chunks.")


# ── Pydantic schemas ──────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str
    top_k: int = FINAL_TOP_K          # caller can override
    max_tokens: int = 128


class ChunkResult(BaseModel):
    chunk_id: str
    source_file: str
    rerank_score: float
    faiss_score: float
    text: str


class QueryResponse(BaseModel):
    query: str
    answer: str
    sources: List[ChunkResult]


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Academic RAG API",
    description="Local RAG system over academic PDFs — LLaMA-3 + FAISS + CrossEncoder reranker",
    version="1.0.0",
)


# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    index_ready = INDEX_FILE.exists()
    chunks_ready = CHUNKS_FILE.exists()
    return {
        "status": "ok",
        "index_ready": index_ready,
        "chunks_ready": chunks_ready,
        "ollama_model": OLLAMA_MODEL,
    }


# ── Ingest endpoint ───────────────────────────────────────────────────────────
@app.post("/ingest")
def ingest(files: List[UploadFile] = File(...)):
    """
    Upload one or more PDFs. They are saved to data/raw/ and ingested
    into data/artifacts/documents.json.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    saved = []

    for upload in files:
        if not upload.filename.endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"{upload.filename} is not a PDF."
            )
        dest = RAW_DIR / upload.filename
        with open(dest, "wb") as f:
            shutil.copyfileobj(upload.file, f)
        saved.append(upload.filename)

    try:
        ingest_pdfs()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")

    return {"message": f"Ingested {len(saved)} file(s).", "files": saved}


# ── Index endpoint (chunk → embed → FAISS) ────────────────────────────────────
@app.post("/index")
def index():
    """
    Runs the full indexing pipeline:
      documents.json → chunks → embeddings → FAISS index
    Reloads the index into memory when done.
    """
    try:
        print("Chunking documents...")
        chunk_documents()

        print("Embedding chunks...")
        embed_chunks()

        print("Building FAISS index...")
        build_index()

        # Reload into memory
        _load_index_and_chunks()

    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Indexing failed: {e}")

    return {
        "message": "Indexing complete.",
        "total_chunks": len(_chunks),
        "total_vectors": _faiss_index.ntotal,
    }


# ── Query endpoint ────────────────────────────────────────────────────────────
@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """
    Ask a question. Returns a grounded answer and the ranked source chunks.
    """
    # Lazy load if not already in memory
    if _faiss_index is None or not _chunks:
        _load_index_and_chunks()

    # 1. Embed query
    query_embedding = embedder.encode([request.query], convert_to_numpy=True)
    faiss.normalize_L2(query_embedding)

    # 2. FAISS retrieval (fetch broader candidate set)
    scores, indices = _faiss_index.search(query_embedding, FAISS_TOP_K)
    candidates = []
    for idx, score in zip(indices[0], scores[0]):
        chunk = _chunks[idx]
        candidates.append({
            "chunk_id":    chunk.get("id"),
            "source_file": chunk.get("source_file"),
            "faiss_score": float(score),
            "text":        chunk.get("text", ""),
        })

    # 3. Rerank
    pairs = [(request.query, c["text"]) for c in candidates]
    rerank_scores = reranker.predict(pairs)
    for c, rs in zip(candidates, rerank_scores):
        c["rerank_score"] = float(rs)
    candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
    top_chunks = candidates[: request.top_k]

    # 4. Build prompt (mirrors your construct_prompt logic)
    context_blocks = []
    for i, ch in enumerate(top_chunks, 1):
        header = (
            f"[Rank {i} | Rerank {ch['rerank_score']:.4f} "
            f"| Source {ch['source_file']} | Chunk {ch['chunk_id']}]"
        )
        context_blocks.append(header + "\n" + ch["text"])

    context = "\n\n".join(context_blocks)
    prompt = f"""You are an academic assistant.

Answer the question strictly using the provided context.
Focus only on aspects that directly answer the question.
RECHECK AND VERIFY FACTS before including them in your answer.

If the answer is not contained in the context, output EXACTLY:
"I do not have enough information to answer this."

Context:
{context}

Question:
{request.query}

Answer:"""

    # 5. Call Ollama
    import requests as http_requests
    try:
        resp = http_requests.post(
            OLLAMA_URL,
            json={
                "model":  OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.2,
                    "top_p":       0.9,
                    "num_predict": request.max_tokens,
                },
            },
            timeout=120,
        )
        resp.raise_for_status()
        answer = resp.json()["response"].strip()
    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"Ollama call failed. Is it running? Error: {e}"
        )

    # 6. Build response
    sources = [
        ChunkResult(
            chunk_id=ch["chunk_id"],
            source_file=ch["source_file"],
            rerank_score=ch["rerank_score"],
            faiss_score=ch["faiss_score"],
            text=ch["text"],
        )
        for ch in top_chunks
    ]

    return QueryResponse(query=request.query, answer=answer, sources=sources)
