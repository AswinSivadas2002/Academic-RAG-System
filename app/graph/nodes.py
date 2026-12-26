from app.graph.state import RAGState
from app.llm import ask_llm


def retrieve(state: RAGState):
    return {
        "chunks": [
            "Attention lets a model focus on the most relevant words.",
            "Transformers are built from attention layers.",
        ]
    }


def generate(state: RAGState):
    ch = state["chunks"]
    q=state["question"]
    joined_ch="\n\n".join(ch)
    prompt = f"""Answer the question using only the context below.
Do not add anything from your own knowledge.
If the context does not contain the answer, reply exactly: Not in your documents.

Context:
{joined_ch}

Question: {q}
"""
    return {
        "answer": ask_llm(prompt)    
        }
