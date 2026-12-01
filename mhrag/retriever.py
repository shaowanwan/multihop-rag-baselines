"""HippoRAG 2 as the retrieval backend (OSU-NLP-Group/HippoRAG, MIT licence).

Two retrieval modes over the same index:
  - "hipporag": HippoRAG 2 retrieval (fact linking + recognition memory + Personalized PageRank)
  - "dense":    dense passage retrieval with the same embedding model (HippoRAG's retrieve_dpr)
The knowledge graph built by HippoRAG's OpenIE step is also exposed as (subject, relation, object) triples
for graph-exploration methods such as Think-on-Graph.
"""
from collections import defaultdict

import numpy as np


def _norm(text):
    from hipporag.utils.misc_utils import text_processing
    return text_processing(text)


class HippoRAGRetriever:
    def __init__(self, save_dir, llm_model, llm_base_url, embedding_model, mode="hipporag"):
        from hipporag import HippoRAG
        assert mode in ("hipporag", "dense")
        self.mode = mode
        self.h = HippoRAG(save_dir=save_dir, llm_model_name=llm_model, llm_base_url=llm_base_url,
                          embedding_model_name=embedding_model)
        self._kg = None

    def index(self, docs):
        self.h.index(docs)

    def _ready(self):
        if not self.h.ready_to_retrieve:
            self.h.prepare_retrieval_objects()

    def retrieve(self, query, k=5):
        """top-k passages (strings) for one query"""
        self._ready()
        fn = self.h.retrieve if self.mode == "hipporag" else self.h.retrieve_dpr
        return list(fn([query], num_to_retrieve=k)[0].docs[:k])

    # ------------------------------------------------------------------ knowledge graph
    def kg(self):
        """adjacency over the OpenIE triples: entity -> [(relation, tail, passage)], both directions"""
        if self._kg is not None:
            return self._kg
        self._ready()
        openie, _ = self.h.load_existing_openie([])
        adj = defaultdict(list)
        names = {}
        p2e = defaultdict(list)                       # passage -> entity keys (OpenIE NER + triple arguments)
        for doc in openie:
            passage = doc.get("passage", "")
            for ent in doc.get("extracted_entities", []):
                if isinstance(ent, str) and ent.strip():
                    k = _norm(ent)
                    names.setdefault(k, ent.strip())
                    if k not in p2e[passage]:
                        p2e[passage].append(k)
            for t in doc.get("extracted_triples", []):
                if len(t) != 3 or not all(isinstance(x, str) and x.strip() for x in t):
                    continue
                s, r, o = (x.strip() for x in t)
                ks, ko = _norm(s), _norm(o)
                names.setdefault(ks, s)
                names.setdefault(ko, o)
                adj[ks].append((r, ko, passage))
                adj[ko].append((f"{r} (inverse)", ks, passage))
                for k in (ks, ko):
                    if k not in p2e[passage]:
                        p2e[passage].append(k)
        keys = [k for k in adj if k]
        emb = self.h.embedding_model.batch_encode([names[k] for k in keys], norm=True) if keys else np.zeros((0, 1))
        self._kg = {"adj": adj, "names": names, "keys": keys, "row": {k: i for i, k in enumerate(keys)},
                    "emb": np.asarray(emb), "p2e": p2e}
        return self._kg

    def _question_vec(self, question):
        from hipporag.prompts.linking import get_query_instruction
        return np.asarray(self.h.embedding_model.batch_encode([question], instruction=get_query_instruction("query_to_node"),
                                                              norm=True))[0]

    def topic_entities(self, question, width=3, seed_passages=None):
        """Starting entities for graph exploration.
        With seed_passages (e.g. the first-round retrieval results): graph entities mentioned in those passages, ranked by
        similarity to the question. Otherwise, or if none are found: graph entities closest to the question."""
        kg = self.kg()
        if not kg["keys"]:
            return []
        q = self._question_vec(question)
        if seed_passages:
            cands = list(dict.fromkeys(k for p in seed_passages for k in kg["p2e"].get(p, []) if k in kg["row"]))
            if cands:
                sims = kg["emb"][[kg["row"][k] for k in cands]] @ q
                return [cands[i] for i in np.argsort(-sims)[:width]]
        sims = kg["emb"] @ q
        return [kg["keys"][i] for i in np.argsort(-sims)[:width]]
