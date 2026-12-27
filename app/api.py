from fastapi import FastAPI
from langfuse.langchain import CallbackHandler
from pydantic import BaseModel
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import FastAPI, Form, HTTPException, UploadFile
from pypdf.errors import PyPdfError

from app.ingest import ingest_pdf


from app.graph.build import graph

app = FastAPI(title="Academic RAG")


class AskRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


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