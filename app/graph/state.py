from typing import TypedDict,List

class RAGState(TypedDict):
    question: str
    chunks: List[str]
    answer:str