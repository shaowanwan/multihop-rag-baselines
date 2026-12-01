"""ITER-RETGEN (Shao et al., 2023): alternate retrieval and generation.

Each round retrieves with the question plus the previous round's full generation, then generates a reasoned answer
from the retrieved passages. The answer of the last round is the output.
"""
from .qa import read


def run(question, retriever, llm, k=5, rounds=3):
    generation, docs_seen, trace, answer = "", [], [], None
    for _ in range(rounds):
        query = question + (" " + generation if generation else "")
        docs = retriever.retrieve(query, k)
        docs_seen += [d for d in docs if d not in docs_seen]
        generation, answer = read(llm, question, docs)
        trace.append({"query": query, "docs": docs, "generation": generation})
    return {"answer": answer, "docs": docs_seen, "trace": trace}
