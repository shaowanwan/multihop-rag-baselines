# multihop-rag-baselines

Three **multi-hop RAG methods** (Self-Ask, ITER-RETGEN, Think-on-Graph) run on one shared **HippoRAG 2** index. All
three use the same corpus, LLM, retriever and evaluation script, so differences come from the reasoning strategy
alone. Any OpenAI-compatible LLM works (a local vLLM server, OpenAI, DashScope).

```mermaid
flowchart LR
    C["Corpus"] --> H["HippoRAG 2 index<br/>OpenIE triples + embeddings + graph"]
    H --> R["Retriever<br/>HippoRAG 2 (PPR) or dense"]
    H --> K["Knowledge graph<br/>(subject, relation, object)"]
    R --> SA["Self-Ask"]
    R --> IR["ITER-RETGEN"]
    K --> TG["Think-on-Graph"]
    SA --> E["Evaluation<br/>EM, F1, recall@k"]
    IR --> E
    TG --> E
```

## Results

First 100 questions of the MuSiQue set released with HippoRAG (corpus of 11,656 passages). The reasoning LLM is
Qwen2.5-7B-Instruct, the embedding model is GritLM-7B, and the OpenIE graph was extracted with qwen-plus.

| Method | Retrieval | EM | F1 | Recall@2 | Recall@5 |
|---|---|---|---|---|---|
| Self-Ask | HippoRAG 2 | .220 | .307 | .443 | .556 |
| ITER-RETGEN | HippoRAG 2 | **.300** | .405 | **.524** | .699 |
| ITER-RETGEN | dense | **.300** | **.417** | .456 | .631 |
| Think-on-Graph | HippoRAG 2 graph | .120 | .174 | .392 | **.713** |

- **ITER-RETGEN is the strongest of the three.** HippoRAG 2 retrieval finds more supporting passages than dense
  retrieval (Recall@5 .699 vs .631), with the same EM.
- **Think-on-Graph recalls passages but answers poorly.** Its recall includes the first-round passages that seed the
  search, while its answer is generated from the collected triples, which OpenIE extracts from raw text and can miss.
- With 100 questions, differences of a few points are within noise.

## Methods

**HippoRAG 2** (Gutiérrez et al., 2025) is the retrieval backend. Offline, an LLM extracts (subject, relation, object)
triples from every passage, and entities and passages become nodes of one graph. At query time, the question is linked
to the most relevant triples, the LLM filters them, and Personalized PageRank spreads from their entities across the
graph, ranking passages that are connected to the question even when they are not similar to it. The same index also
supports plain dense retrieval, which is the reference row above.

| Method | How it reasons | What it uses from HippoRAG |
|---|---|---|
| **Self-Ask** (Press et al., 2023) | breaks the question into follow-up questions, answers each from retrieved passages, then gives the final answer | passage retrieval per follow-up |
| **ITER-RETGEN** (Shao et al., 2023) | alternates retrieval and generation: each round retrieves with the question plus the previous answer draft | passage retrieval per round |
| **Think-on-Graph** (Sun et al., 2024) | beam search over graph paths: the LLM picks relations, scores the entities they lead to, and stops once the collected triples suffice | the OpenIE knowledge graph |

- **One retriever interface.** Methods only call `retrieve(query, k)` or read the knowledge graph, so the backend
  switches between HippoRAG 2 and dense retrieval with `--retrieval`.
- **Think-on-Graph on raw text.** ToG was designed for curated graphs (Freebase, Wikidata). Here it runs on the triples
  HippoRAG extracts. The search starts from entities in the first-round retrieved passages, and each triple keeps a
  pointer to its source passage, so ToG's paths can also be scored as retrieved evidence.
- **Same evaluation for all.** Exact match and F1 against the gold answer and its aliases. Recall@2/5 is the share of
  gold supporting passages among the passages each method used.

## Quick start

```bash
pip install -r requirements.txt              # hipporag==2.0.0a4 (includes vLLM)

# 1. serve a local LLM behind an OpenAI-compatible endpoint
python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen2.5-7B-Instruct --port 8000 &
export OPENAI_API_KEY=EMPTY

# 2. index, run the three methods and evaluate
python run.py --data musique.json --n 100 --methods self_ask iter_retgen tog \
    --llm Qwen/Qwen2.5-7B-Instruct --llm-base-url http://localhost:8000/v1 \
    --embedding GritLM/GritLM-7B
```

Data uses the HippoRAG format: a JSON list of questions with `question`, `answer`, `answer_aliases` and `paragraphs`
(`title`, `paragraph_text`, `is_supporting`). Without `--corpus`, the corpus is built from the paragraphs of the
selected questions. To reuse an existing OpenIE extraction, place `openie_results_ner_<llm>.json` in `--save-dir`.
Per-question outputs (answer, passages used, reasoning trace) are written as JSONL to `--out`.
`scripts/smoke_slurm.sh` runs everything on one Slurm GPU node.

## Acknowledgements

- Retrieval backend: [HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG) (MIT). The reader prompt follows its QA
  prompt.
- Self-Ask prompt format: [ofirpress/self-ask](https://github.com/ofirpress/self-ask) (MIT).
- Think-on-Graph: [IDEA-FinAI/ToG](https://github.com/IDEA-FinAI/ToG). That repository has no licence, so its prompts
  are not redistributed here: `mhrag/tog.py` downloads them from a pinned commit at first use.
