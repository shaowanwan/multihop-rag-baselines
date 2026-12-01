"""Think-on-Graph (Sun et al., 2024) on the knowledge graph that HippoRAG builds with OpenIE.

Beam search over (entity, relation, entity) paths: starting from topic entities, the LLM picks relevant relations,
scores the tail entities, keeps the top `width` paths, and after each depth decides whether the triples collected so
far are enough to answer. Search follows the official Wikidata setting (width 3, depth 3).

The official repository (github.com/IDEA-FinAI/ToG) has no open-source licence, so its prompts are not copied here:
they are downloaded from a pinned commit at first use and cached locally.
"""
import os
import random
import re
import urllib.request

TOG_COMMIT = "7ccbb92e17579f934bb778386230de47eca0ab67"
TOG_PROMPTS_URL = f"https://raw.githubusercontent.com/IDEA-FinAI/ToG/{TOG_COMMIT}/ToG/prompt_list.py"
_CACHE = os.path.join(os.getenv("MHRAG_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "mhrag")),
                      f"tog_prompt_list_{TOG_COMMIT[:8]}.py")
SYSTEM = "You are an AI assistant that helps people find information."


def load_prompts():
    if not os.path.exists(_CACHE) or os.path.getsize(_CACHE) == 0:
        os.makedirs(os.path.dirname(_CACHE), exist_ok=True)
        urllib.request.urlretrieve(TOG_PROMPTS_URL, _CACHE)
    ns = {}
    exec(open(_CACHE, encoding="utf-8").read(), ns)   # module of string constants only
    return ns


def _braces(text):
    return re.findall(r"\{([^{}]*)\}", text or "")


def _chain_text(paths):
    return "\n".join(", ".join(p) for p in paths)


def _parse_relations(response, rels):
    """(relation, score) pairs from a relation-pruning reply. Accepts the official '{relation (Score: x)}' form and
    common variants from smaller chat models (no braces, list numbers, markdown)."""
    out = []
    for line in response.splitlines():
        m = re.search(r"\(Score:\s*([0-9.]+)\)", line)
        if not m:
            continue
        name = line[:m.start()]
        name = (name[name.rfind("{") + 1:] if "{" in name else name).strip(" *:{")
        num = re.match(r"^(\d+)\.?$", name)                       # the model answered with the relation's number
        if not num:
            name = re.sub(r"^[\s*\-#>]*(\d+\.)?[\s*]*", "", name).strip(" *:{")
        if num and 1 <= int(num.group(1)) <= len(rels):
            rel = rels[int(num.group(1)) - 1]
        else:
            rel = next((r for r in rels if r.lower() == name.lower()), None) or \
                next((r for r in rels if name and (name.lower() in r.lower() or r.lower() in name.lower())), None)
        if rel and rel not in [r for r, _ in out]:
            out.append((rel, float(m.group(1).rstrip("."))))
    return out


def _short_answer(response):
    b = _braces(response)
    if len(b) >= 2 and b[0].strip().lower() == "yes":
        return b[-1].strip()
    if b:
        return b[0].strip()
    m = re.search(r"answer(?: to the question)? is:?\s*(.+?)(?:\.\s|\.$|\n|$)", response or "", re.IGNORECASE)
    return (m.group(1) if m else (response or "").split("\n")[0][:100]).strip().strip("*\"'")


def run(question, retriever, llm, width=3, depth=3, max_tail_candidates=20, seed_k=5):
    P = load_prompts()
    kg = retriever.kg()
    adj, names = kg["adj"], kg["names"]
    ask = lambda prompt: llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}], max_tokens=1024)

    # starting entities: entities of the first-round retrieval results (same retriever as the other methods)
    seed_docs = retriever.retrieve(question, seed_k)
    topic = retriever.topic_entities(question, width, seed_passages=seed_docs)
    paths, passages, used, response, how = [], [], set(), None, None
    trace = [{"seed_entities": [names[e] for e in topic]}]
    for d in range(1, depth + 1):
        # 1. relation exploration: the LLM picks up to `width` relations per topic entity
        chosen = []
        for e in topic:
            rels = sorted({r for r, _, _ in adj.get(e, []) if (e, r) not in used})
            if not rels:
                continue
            prompt = (P["extract_relation_prompt_wiki"] % (width, width) + question + "\nTopic Entity: " + names[e]
                      + "\nRelations:\n" + "\n".join(f"{i}. {r}" for i, r in enumerate(rels, 1)) + "\nA: ")
            resp = ask(prompt)
            picked = _parse_relations(resp, rels)
            trace.append({"depth": d, "entity": names[e], "n_relations": len(rels), "picked": picked,
                          "raw": resp[:400]})
            chosen += [(e, rel, score) for rel, score in picked]
        # 2. entity exploration: the LLM scores the tail entities of each chosen relation
        cands = []
        for e, rel, rscore in chosen:
            tails = sorted({(t, p) for r, t, p in adj[e] if r == rel})
            if len(tails) >= max_tail_candidates:
                tails = sorted(random.Random(0).sample(tails, 10))
            tail_names = [names[t] for t, _ in tails]
            if len(tails) == 1:
                scores = [rscore]
            else:
                raw = ask(P["score_entity_candidates_prompt_wiki"].format(question, rel) + "; ".join(tail_names) + "\nScore: ")
                s = [float(x) for x in re.findall(r"\d+\.\d+", raw)]
                scores = [x * rscore for x in s] if len(s) == len(tails) and any(s) else [rscore / len(tails)] * len(tails)
            cands += [(sc, e, rel, t, p) for (t, p), sc in zip(tails, scores)]
        kept = [c for c in sorted(cands, key=lambda c: -c[0])[:width] if c[0] > 0]
        if not kept:
            how = f"no_more_paths_at_depth_{d}"
            break
        for _, e, rel, t, p in kept:
            paths.append((names[e], rel, names[t]))
            used.add((e, rel))
            if p not in passages:
                passages.append(p)
        # 3. reasoning: are the collected triples enough to answer?
        resp = ask(P["prompt_evaluate_wiki"] + question + "\nKnowledge Triplets: " + _chain_text(paths) + "\nA: ")
        trace.append({"depth": d, "kept": [(names[e], rel, names[t], round(sc, 3)) for sc, e, rel, t, _ in kept],
                      "evaluate": resp})
        b = _braces(resp)
        if b and b[0].strip().lower() == "yes":
            response, how = resp, f"answered_at_depth_{d}"
            break
        topic = [t for _, _, _, t, _ in kept]
    if response is None:
        if paths:
            response = ask(P["answer_prompt_wiki"] + question + "\nKnowledge Triplets: " + _chain_text(paths) + "\nA: ")
            how = how or "depth_exhausted"
        else:
            response = ask(P["cot_prompt"] + "\n\nQ: " + question + "\nA:")
            how = how or "no_topic_paths"
    docs = passages + [p for p in seed_docs if p not in passages]   # path evidence first, then the seed passages
    return {"answer": _short_answer(response), "docs": docs, "trace": trace, "paths": paths, "end": how}
