# multihop-rag-baselines

Evaluates classic multi-hop RAG baselines on two axes: **how passages are retrieved** and **how the LLM reasons
across hops**, plus their combinations.

**Retrievers** (used alone, they form the single-round baselines: retrieve once, then answer)
- **Dense retrieval**: passages ranked by embedding similarity to the query.
- **HippoRAG 2**: a knowledge graph built from the corpus; Personalized PageRank spreads from the entities in the
  question, reaching passages that are connected to it but not similar to it.

**Reasoning methods** (each runs on top of a retriever)
- **Self-Ask** (question decomposition): splits the question into follow-up questions and answers them one by one.
- **ITER-RETGEN** (iterative retrieval and generation): retrieves again with its previous answer draft, so later
  rounds can find passages the question alone does not point to.
- **Think-on-Graph** (LLM graph exploration): walks the HippoRAG knowledge graph, choosing relations and entities
  step by step.

Every combination uses the same corpus, LLM and evaluation, so the effect of the retriever and of the reasoning
method can be separated.

```mermaid
flowchart LR
    C["Corpus"] --> H["HippoRAG 2 index<br/>OpenIE triples + embeddings + graph"]
    H --> R["Retriever<br/>HippoRAG 2 (PPR) or dense"]
    H --> K["Knowledge graph<br/>(subject, relation, object)"]
    R --> SA["Self-Ask"]
    R --> IR["ITER-RETGEN"]
    K --> TG["Think-on-Graph"]
    SA --> E["Evaluation<br/>EM, F1, recall"]
    IR --> E
    TG --> E
```

## Results

First 100 questions of the MuSiQue set released with HippoRAG (corpus of 11,656 passages). The reasoning LLM is
Qwen2.5-7B-Instruct, the embedding model is GritLM-7B, and the OpenIE graph was extracted with qwen-plus.

| Method | Retrieval | EM | F1 | Recall | Passages read |
|---|---|---|---|---|---|
| Single round | HippoRAG 2 | .160 | .258 | .699 | 5.0 |
| Single round | dense | .150 | .276 | .631 | 5.0 |
| Self-Ask | HippoRAG 2 | .220 | .307 | .798 | 9.4 |
| Self-Ask | dense | .230 | .290 | .754 | 9.5 |
| ITER-RETGEN | HippoRAG 2 | **.300** | .405 | .823 | 7.4 |
| ITER-RETGEN | dense | **.300** | **.417** | **.830** | 7.6 |
| Think-on-Graph | HippoRAG 2 graph | .120 | .174 | .730 | 5.8 |

Recall is the share of gold supporting passages among all passages a method read, over all rounds.

- **Iteration matters more than the retriever.** ITER-RETGEN nearly doubles the EM of single-round RAG (.300 vs
  .160), with either retriever.
- **HippoRAG 2 helps most in the first round.** In a single round it finds more supporting passages than dense
  retrieval (recall .699 vs .631). After several rounds of ITER-RETGEN the gap closes (.823 vs .830).
- **Think-on-Graph rarely completes a path on triples extracted from raw text.** Of 100 questions, 54 searches reach a
  dead end, 40 use up the depth limit, and 6 answer from the graph. Most of its recall comes from the first-round
  passages that seed the search (.699 of .730), and its answer is generated from the collected triples only.
- With 100 questions, differences of a few points are within noise.

**ITER-RETGEN by round.** R@5 is the recall of the 5 passages retrieved in that round; cumulative recall counts all
passages read so far.

| Round | HippoRAG 2 EM | HippoRAG 2 R@5 | HippoRAG 2 cumulative | Dense EM | Dense R@5 | Dense cumulative |
|---|---|---|---|---|---|---|
| 1 | .160 | .699 | .699 | .150 | .631 | .631 |
| 2 | .290 | .759 | .802 | .230 | .779 | .811 |
| 3 | .300 | .770 | .823 | .300 | .765 | .830 |

HippoRAG 2 leads in the first round. From the second round on, retrieving with the question plus the previous answer
draft lets dense retrieval reach the same recall.

## Methods

**HippoRAG 2** (Gutiérrez et al., 2025) is the retrieval backend. Offline, an LLM extracts (subject, relation, object)
triples from every passage, and entities and passages become nodes of one graph. At query time, the question is linked
to the most relevant triples, the LLM filters them, and Personalized PageRank spreads from their entities across the
graph, ranking passages that are connected to the question even when they are not similar to it. The same index also
supports plain dense retrieval, which gives the dense rows above.

| Method | How it reasons | What it uses from HippoRAG |
|---|---|---|
| **Single round** | retrieves once with the question and answers from the top 5 passages | passage retrieval |
| **Self-Ask** (Press et al., 2023) | breaks the question into follow-up questions, answers each from retrieved passages, then gives the final answer | passage retrieval per follow-up |
| **ITER-RETGEN** (Shao et al., 2023) | alternates retrieval and generation: each round retrieves with the question plus the previous answer draft | passage retrieval per round |
| **Think-on-Graph** (Sun et al., 2024) | beam search over graph paths: the LLM picks relations, scores the entities they lead to, and stops once the collected triples suffice | the OpenIE knowledge graph |

- **One retriever interface.** Methods only call `retrieve(query, k)` or read the knowledge graph, so the backend
  switches between HippoRAG 2 and dense retrieval with `--retrieval`.
- **Think-on-Graph on raw text.** ToG was designed for curated graphs (Freebase, Wikidata). Here it runs on the triples
  HippoRAG extracts. The search starts from entities in the first-round retrieved passages, and each triple keeps a
  pointer to its source passage, so ToG's paths can also be scored as retrieved evidence.
- **Same evaluation for all.** Exact match and F1 against the gold answer and its aliases, and recall of the gold
  supporting passages among all passages each method read.

## Quick start

```bash
pip install -r requirements.txt              # hipporag==2.0.0a4 (includes vLLM)

# 1. serve a local LLM behind an OpenAI-compatible endpoint
python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen2.5-7B-Instruct --port 8000 &
export OPENAI_API_KEY=EMPTY

# 2. index, run the methods and evaluate
python run.py --data musique.json --n 100 --methods single self_ask iter_retgen tog \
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
