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
    print(graph.invoke({"question": "What is attention?"}))
