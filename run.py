"""Run multi-hop RAG baselines on a HippoRAG 2 index.

Data: a JSON list of questions in the HippoRAG format, each with "question", "answer" (+ optional
"answer_aliases") and "paragraphs": [{"title", "paragraph_text", "is_supporting"}]. The corpus is either given with
--corpus ([{"title", "text"}]) or built from the paragraphs of the selected questions.

Example:
  python run.py --data musique.json --n 5 --methods self_ask iter_retgen tog \
      --llm Qwen2.5-7B-Instruct --llm-base-url http://localhost:8000/v1 --embedding /models/NV-Embed-v2
"""
import argparse
import json
import os
import time

from mhrag import iter_retgen, self_ask, tog
from mhrag.llm import ChatLLM
from mhrag.qa import em, f1, recall_at_k
from mhrag.retriever import HippoRAGRetriever

METHODS = {"self_ask": self_ask.run, "iter_retgen": iter_retgen.run, "tog": tog.run}


def load(args):
    data = json.load(open(args.data))[args.start:args.start + args.n]
    if args.corpus:
        corpus = [f"{d['title']}\n{d['text']}" for d in json.load(open(args.corpus))]
    else:
        corpus = list(dict.fromkeys(f"{p['title']}\n{p['paragraph_text']}" for q in data for p in q["paragraphs"]))
    return data, corpus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--corpus")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--retrieval", default="hipporag", choices=["hipporag", "dense"])
    ap.add_argument("--llm", required=True)
    ap.add_argument("--llm-base-url")
    ap.add_argument("--embedding", default="GritLM/GritLM-7B")
    ap.add_argument("--save-dir", default="outputs/index")
    ap.add_argument("--out", default="outputs/results")
    a = ap.parse_args()

    data, corpus = load(a)
    os.makedirs(a.out, exist_ok=True)
    llm = ChatLLM(a.llm, a.llm_base_url)
    retriever = HippoRAGRetriever(a.save_dir, a.llm, a.llm_base_url, a.embedding, mode=a.retrieval)
    t0 = time.time()
    retriever.index(corpus)
    print(f"indexed {len(corpus)} passages in {time.time() - t0:.0f}s", flush=True)

    for name in a.methods:
        path = os.path.join(a.out, f"{name}_{a.retrieval}.jsonl")
        rows, t0 = [], time.time()
        with open(path, "w") as fout:
            for i, q in enumerate(data):
                golds = [q["answer"]] + q.get("answer_aliases", [])
                gold_docs = [f"{p['title']}\n{p['paragraph_text']}" for p in q["paragraphs"] if p.get("is_supporting")]
                out = METHODS[name](q["question"], retriever, llm)
                row = {"i": a.start + i, "question": q["question"], "gold": golds, "answer": out["answer"] or "",
                       "em": em(out["answer"] or "", golds), "f1": f1(out["answer"] or "", golds),
                       "recall@2": recall_at_k(out["docs"], gold_docs, 2), "recall@5": recall_at_k(out["docs"], gold_docs, 5),
                       **{k: v for k, v in out.items() if k not in ("answer",)}}
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows.append(row)
                print(f"[{name}] {i + 1}/{len(data)} answer={row['answer'][:50]!r} gold={golds[0][:40]!r} "
                      f"docs={len(out['docs'])}", flush=True)
        n = len(rows)
        print(f"[{name}] done: {n} questions, {time.time() - t0:.0f}s, "
              + " ".join(f"{k}={sum(r[k] for r in rows) / n:.3f}" for k in ("em", "f1", "recall@2", "recall@5")), flush=True)
    print(f"LLM calls: {llm.calls}")


if __name__ == "__main__":
    main()
