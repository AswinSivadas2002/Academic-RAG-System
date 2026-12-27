from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from langfuse.langchain import CallbackHandler
from openai import OpenAIError
from pydantic import BaseModel
from pypdf.errors import PyPdfError
from qdrant_client.http.exceptions import ApiException

from app import store
from app.graph.build import graph
from app.ingest import ingest_pdf

app = FastAPI(title="Academic RAG")


@app.exception_handler(OpenAIError)
def llm_failed(request, error):
    print(f"LLM error: {error}", flush=True)
    return JSONResponse({"detail": "The language model is not available"}, 502)


@app.exception_handler(ApiException)
def qdrant_failed(request, error):
    print(f"Qdrant error: {error}", flush=True)
    return JSONResponse({"detail": "The document database is not available"}, 503)


class AskRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    store.get_client().get_collections()
    store.dense_model()
    store.sparse_model()
    return {"status": "ready"}


@app.post("/ask")
def ask(request: AskRequest):
    result = graph.invoke(
        {"question": request.question},
        config={"callbacks": [CallbackHandler()]},
    )
    sources = [
        {"filename": c["filename"], "page": c["page"]} for c in result["chunks"]
    ]
    return {"answer": result["answer"], "sources": sources}


@app.post("/documents")
def upload(file: UploadFile, course: str = Form(min_length=1)):
    filename = Path(file.filename or "").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are accepted")

    with TemporaryDirectory() as folder:
        path = Path(folder) / filename
        path.write_bytes(file.file.read())
        try:
            count = ingest_pdf(path, course)
        except (ValueError, PyPdfError) as error:
            raise HTTPException(422, f"Could not read {filename}: {error}")

    return {"filename": filename, "course": course, "chunks": count}
