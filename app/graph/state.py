from typing import TypedDict,List

class RAGState(TypedDict):
    question: str
    chunks: List[dict]
    answer:str