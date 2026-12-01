"""Reader prompt (HippoRAG's one-shot QA prompt, MIT), answer extraction and metrics (EM, F1, recall@k)."""
import re
import string
from collections import Counter

QA_SYSTEM = (
    'As an advanced reading comprehension assistant, your task is to analyze text passages and corresponding questions '
    'meticulously. Your response start after "Thought: ", where you will methodically break down the reasoning process, '
    'illustrating how you arrive at conclusions. Conclude with "Answer: " to present a concise, definitive response, '
    'devoid of additional elaborations.'
)
QA_DEMO_INPUT = (
    "Wikipedia Title: Neville A. Stanton\nNeville A. Stanton is a British Professor of Human Factors and Ergonomics at "
    "the University of Southampton.\n\n"
    "Wikipedia Title: Southampton\nThe University of Southampton, which was founded in 1862 and received its Royal Charter "
    "as a university in 1952, has over 22,000 students.\n\n"
    "Question: When was Neville A. Stanton's employer founded?\nThought: "
)
QA_DEMO_OUTPUT = ("The employer of Neville A. Stanton is University of Southampton. The University of Southampton was "
                  "founded in 1862.\nAnswer: 1862.")


def format_passages(docs):
    return "".join(f"Wikipedia Title: {d}\n\n" for d in docs)


def extract_answer(text, marker="Answer:"):
    m = re.search(re.escape(marker) + r"\s*(.+?)(?:\.\s*$|\n|$)", text or "", re.IGNORECASE | re.DOTALL)
    return (m.group(1) if m else (text or "")).strip().strip('"').strip("'").rstrip(".").strip()


def read(llm, question, docs):
    """answer a question from passages; returns (full generation, extracted answer)"""
    out = llm.chat([{"role": "system", "content": QA_SYSTEM},
                    {"role": "user", "content": QA_DEMO_INPUT},
                    {"role": "assistant", "content": QA_DEMO_OUTPUT},
                    {"role": "user", "content": format_passages(docs) + f"Question: {question}\nThought: "}])
    return out, extract_answer(out)


# ------------------------------------------------------------------ metrics
def normalize(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em(pred, golds):
    return float(any(normalize(pred) == normalize(g) for g in golds))


def f1(pred, golds):
    def one(p, g):
        pt, gt = normalize(p).split(), normalize(g).split()
        common = sum((Counter(pt) & Counter(gt)).values())
        if not pt or not gt or common == 0:
            return 0.0
        prec, rec = common / len(pt), common / len(gt)
        return 2 * prec * rec / (prec + rec)
    return max(one(pred, g) for g in golds)


def recall_at_k(retrieved, gold_docs, k):
    if not gold_docs:
        return 0.0
    top = set(retrieved[:k])
    return sum(g in top for g in gold_docs) / len(gold_docs)


def recall_all(used, gold_docs):
    """share of gold supporting passages among all passages a method retrieved or read, in any round"""
    return recall_at_k(used, gold_docs, len(used))
