"""Self-Ask (Press et al., 2023), with the search engine replaced by the retriever.

The model writes follow-up questions; each follow-up is answered from the top-k retrieved passages in one sentence
(the "intermediate answer"), and the chain continues until "So the final answer is:".
Demo and format follow the official prompt (github.com/ofirpress/self-ask, MIT).
"""
import re

from .qa import read

INSTRUCTION = ("Continue the text below in exactly the same format as the example. Ask one follow-up question at a time, "
               "starting with 'Follow up:'. When you know the answer, end with 'So the final answer is: <short answer>'. "
               "Do not ask the user for clarification.\n\n")
FINAL = re.compile(r"(?:so the final answer is|final answer)\W*:?\**\s*(.+?)(?:\.\s*$|\n|$)", re.IGNORECASE | re.DOTALL)

DEMO = (
    "Question: When was Neville A. Stanton's employer founded?\n"
    "Are follow up questions needed here: Yes.\n"
    "Follow up: Who is Neville A. Stanton's employer?\n"
    "Intermediate answer: Neville A. Stanton is a British Professor of Human Factors and Ergonomics at the University of Southampton.\n"
    "Follow up: When was the University of Southampton founded?\n"
    "Intermediate answer: The University of Southampton was founded in 1862 and received its Royal Charter as a university in 1952.\n"
    "So the final answer is: 1862\n\n"
)


def _intermediate_answer(llm, sub_q, docs):
    prompt = ("Passages:\n" + "\n\n".join(docs) + f"\n\nQuestion: {sub_q}\n"
              "Provide a brief, factual answer in ONE sentence based on the passages. "
              "If the passages don't contain the answer, say 'Information not found in passages.'")
    return llm.chat(prompt, max_tokens=100).strip()


def run(question, retriever, llm, k=5, max_follow_ups=3):
    prompt = INSTRUCTION + DEMO + f"Question: {question}\nAre follow up questions needed here:"
    generated, docs_seen, trace, answer = "", [], [], None
    for step in range(max_follow_ups + 1):
        out = llm.chat(prompt + generated, stop=["\nIntermediate answer:"], max_tokens=256)
        generated += out
        m = FINAL.search(out)
        if m:
            answer = m.group(1).strip().strip("*").strip('"').rstrip(".").strip()
            break
        fu = re.findall(r"follow up:\s*(.+)", out, re.IGNORECASE)
        if not fu or step == max_follow_ups:
            break
        sub_q = fu[-1].strip()
        docs = retriever.retrieve(sub_q, k)
        docs_seen += [d for d in docs if d not in docs_seen]
        ia = _intermediate_answer(llm, sub_q, docs)
        generated += f"\nIntermediate answer: {ia}\n"
        trace.append({"follow_up": sub_q, "intermediate_answer": ia})
    if not docs_seen:                       # the model asked nothing: retrieve once for the question itself
        docs_seen = retriever.retrieve(question, k)
    fallback = not answer
    if fallback:                            # no parsable final answer: answer from the passages seen so far
        answer = read(llm, question, docs_seen[:k])[1]
    return {"answer": answer, "docs": docs_seen, "trace": trace, "chain": generated, "reader_fallback": fallback}
