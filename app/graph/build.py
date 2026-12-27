from langfuse import get_client
from langfuse.langchain import CallbackHandler
from app.graph.state import RAGState
from app.graph.nodes import retrieve,generate
from langgraph.graph import StateGraph,START,END


builder = StateGraph(RAGState)
builder.add_node("retrieve",retrieve)
builder.add_node("generate",generate)
builder.add_edge(START,"retrieve")
builder.add_edge("retrieve","generate")
builder.add_edge("generate",END)
graph=builder.compile()

if __name__ == "__main__":
    result = graph.invoke(
        {"question": "What does temperature do during decoding?"},
        config={"callbacks": [CallbackHandler()]},
    )
    for c in result["chunks"]:
        print(c["filename"], "p.", c["page"])
    print()
    print(result["answer"])
    get_client().flush()