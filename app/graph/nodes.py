from app import store
from app.graph.state import RAGState
from app.llm import ask_llm


SYSTEM_PROMPT = """You answer a student's questions about their lecture slides.
Use only the slides provided. Do not add anything from your own knowledge.
After each fact, cite its source in square brackets, like [file.pdf, p. 3].
Explain directly and simply, like a tutor. Do not mention "the slides" in your answer.
If the slides do not contain the answer, reply exactly: Not in your documents."""


def retrieve(state: RAGState):
    return {"chunks": store.search(state["question"])}


def generate(state: RAGState):
    if not state["chunks"]:
        return {"answer": "No documents found. Upload a PDF first."}

    parts = []
    for c in state["chunks"]:
        parts.append(f"[{c['filename']}, p. {c['page']}]\n{c['text']}")
    context = "\n\n".join(parts)

    user = f"Slides:\n{context}\n\nQuestion: {state['question']}"
    return {"answer": ask_llm(SYSTEM_PROMPT, user)}
