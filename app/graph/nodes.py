from app import store
from app.graph.state import RAGState
from app.llm import ask_llm


def retrieve(state: RAGState):
    return {"chunks": store.search(state["question"])}


def generate(state: RAGState):
    parts = []
    for c in state["chunks"]:
        parts.append(f"[{c['filename']}, p. {c['page']}]\n{c['text']}")
    context = "\n\n".join(parts)

    prompt = f"""Answer the question using only the context below.
Do not add anything from your own knowledge.
After each fact, cite its source in square brackets, like [file.pdf, p. 3].
If the context does not contain the answer, reply exactly: Not in your documents.

Context:
{context}

Question: {state["question"]}
"""

    return {"answer": ask_llm(prompt)}