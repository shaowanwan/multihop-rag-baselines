"""Single-round RAG: retrieve once with the question, read the top-k passages, answer (the standard HippoRAG 2 QA setup)."""
from .qa import read


def run(question, retriever, llm, k=5):
    docs = retriever.retrieve(question, k)
    return {"answer": read(llm, question, docs)[1], "docs": docs}
