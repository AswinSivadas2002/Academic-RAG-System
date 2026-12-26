from app.graph.state import RAGState

def retrieve(state: RAGState):
    return {
        "chunks": [
            "Attention lets a model focus on the most relevant words.",
            "Transformers are built from attention layers.",
        ]
    }


def generate(state: RAGState):
    ch = state["chunks"]
    joined_ch=" ".join(ch)
    return {
        "answer": joined_ch    
        }
