# Vietnam Travel RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that plans Vietnam travel itineraries, built and evaluated on Kaggle using a local LLM (Qwen2 via Ollama), dense retrieval (Sentence-Transformers + FAISS), and Gradio for the UI.

Kaggle benchmark results show that hybrid retrieval found the expected source title in the top five for **27 of 30 model-generated paraphrases**, compared with **26 of 30** for each baseline. See the [hybrid retrieval benchmark](#hybrid-retrieval-benchmark-on-kaggle) for the full comparison.

[Run the notebook](travel-ai.ipynb) · [Retriever comparison (CSV)](retriever_comparison_fixed.csv) · [Top-k ablation (CSV)](ablation_topk.csv)

---

## Table of Contents
- [Architecture](#architecture)
- [Setup](#setup)
- [How It Works](#how-it-works)
- [Experimental Results](#experimental-results)
- [Error Analysis](#error-analysis)
- [Limitations](#limitations)
- [Future Work](#future-work)

---

## Architecture

```
User query
   │
   ▼
[Intent Extraction] ──▶ Ollama (Qwen2, JSON-constrained output)
   │  extracts: city, number of days
   ▼
[Dense Retrieval] ──▶ Sentence-Transformers (vietnamese-bi-encoder) + FAISS
   │  retrieves top-k relevant tourism passages (chunked, with citations)
   ▼
[Weather Context] ──▶ Vietnam weather dataset (latest observation for the city)
   │
   ▼
[Prompt Assembly] ──▶ retrieved passages + weather + chat history + user request
   │
   ▼
[Generation] ──▶ Ollama (Qwen2) generates a day-by-day itinerary with food suggestions
   │
   ▼
Response + source citations ──▶ Gradio ChatInterface
```

**Stack:**
- **LLM:** Qwen2 (7B), served locally via [Ollama](https://ollama.com), called through its HTTP API (not the CLI, for speed and reliability)
- **Retriever:** `bkai-foundation-models/vietnamese-bi-encoder` (Sentence-Transformers) + FAISS (`IndexFlatIP`, cosine similarity via normalized vectors)
- **Data:** [Vietnam Tourism QA dataset](https://www.kaggle.com/datasets/vuonglsts/vietnam-tourism-v2) (~2,772 passages → 11,194 chunks after splitting) + a Vietnam weather dataset
- **UI:** Gradio `ChatInterface`
- **Environment:** Kaggle Notebook (GPU for LLM inference, CPU for embedding — see [Limitations](#limitations))

---

## Setup

```bash
apt-get update && apt-get install -y zstd
curl -fsSL https://ollama.com/install.sh | sh
python -m pip install -r requirements.txt
```

Run the install commands from the repository root. In [the notebook](travel-ai.ipynb), point `TRAIN_PATH` and `VALID_PATH` to the tourism JSON files, and `WEATHER_PATH` and `CLUSTER_PATH` to the weather CSV files. The defaults refer to Kaggle-mounted inputs. Run the data, index and model setup cells in order before launching the demo or running the evaluation.

⚠️ On Kaggle, `demo.launch(share=True)` is required to get an accessible public URL — `localhost` is not exposed to the browser outside the Kaggle VM.

---

## How It Works

1. **Chunking:** Tourism passages are split into ~400-character chunks with 80-character overlap to keep retrieval granularity reasonable.
2. **Indexing:** All chunks are embedded once and stored in a FAISS flat index (cosine similarity via L2-normalized vectors).
3. **Intent extraction:** The LLM is prompted with few-shot examples and Ollama's `format: json` option to reliably extract `{city, days}` from free-form user input.
4. **Retrieval + citation:** The top-3 most relevant chunks for the requested city are retrieved and their source titles are shown to the user alongside the generated answer.
5. **Weather grounding:** The latest weather observation for the requested city/province is pulled from a separate dataset and injected into the prompt.
6. **Generation:** The LLM produces a day-by-day itinerary conditioned on retrieved passages, weather, and recent chat history.

---

## Experimental Results

### Hybrid retrieval benchmark on Kaggle

[Benchmark notebook](travel_rrf_benchmark.ipynb) · [Kaggle run metrics](hybrid_retrieval_metrics.csv)

The notebook combines the top 20 TF-IDF and dense chunk candidates with Reciprocal Rank Fusion. It evaluates all three retrievers on the same 50 verbatim queries and 30 Qwen-generated paraphrases. A hit means that an expected document title appears among the top five retrieved chunks.

| Query set | Method | Hits at 5 | Recall@5 | MRR@5 |
|---|---|---:|---:|---:|
| Verbatim | TF-IDF | 50/50 | 1.0000 | 0.9840 |
| Verbatim | Dense | 48/50 | 0.9600 | 0.8933 |
| Verbatim | Hybrid RRF | 50/50 | 1.0000 | 0.9733 |
| Generated paraphrases | TF-IDF | 26/30 | 0.8667 | 0.7956 |
| Generated paraphrases | Dense | 26/30 | 0.8667 | 0.8178 |
| Generated paraphrases | Hybrid RRF | 27/30 | 0.9000 | 0.8344 |

Hybrid added one hit over each baseline on the generated paraphrases. TF-IDF had the highest MRR@5 for verbatim queries. These figures describe one title-level retrieval run, and answer quality needs a separate evaluation. The earlier comparison below used a different set of generated questions.

### Earlier dense retrieval experiment

Retrieval quality was evaluated on two auto-generated query sets (50 and 30 samples respectively, matched at the **document-title level** to avoid false negatives from chunking):

- **Verbatim queries:** query = title + a literal snippet copied from the source passage (favors keyword matching).
- **Paraphrased queries:** query = a natural-language question generated by the LLM from the passage content, without reusing its exact wording (more representative of real user input).

### Retriever comparison

| Query set | Retriever | Recall@5 | MRR@5 |
|---|---|---:|---:|
| Verbatim (50) | TF-IDF | 1.0000 | 0.9867 |
| Verbatim (50) | Dense (FAISS) | 0.9800 | 0.9400 |
| Paraphrased (30) | TF-IDF | 0.8333 | 0.8067 |
| Paraphrased (30) | Dense (FAISS) | 0.9000 | 0.8289 |

These values come from the [saved comparison run](retriever_comparison_fixed.csv). A hit means that at least one of the top five chunks has the expected document title. This experiment measures retrieval. Answer accuracy requires a separate evaluation.

### Ablation: effect of top-k (dense retrieval, paraphrased queries, title-level matching)

| top_k | Recall@k | MRR |
|---|---|---|
| 1 | 0.800 | 0.800 |
| 3 | 0.867 | 0.822 |
| 5 | 0.900 | 0.829 |
| 10 | 0.933 | 0.833 |

Recall improves steadily with larger `top_k`, but MRR plateaus quickly after `k=3` — meaning most of the ranking quality is already captured by the first few results, and retrieving more candidates mainly helps the rare cases where the correct document is ranked slightly lower. This supports keeping `top_k` small (3–5) in production to control prompt length without a large accuracy cost.

---

## Error Analysis

Manual inspection of retrieval failures surfaced two recurring patterns:

1. **Near-duplicate passages:** Some documents share very similar content (e.g., different beach-city descriptions using similar phrasing), causing the retriever to confuse semantically close but distinct topics (see e.g. "Hải sản tươi sống" vs "Vịnh Hạ Long" confusion).
2. **Chunk-boundary information loss:** Because chunking splits passages independently of sentence structure, some chunks lose the topic-identifying context (e.g., a chunk that never mentions the city name because it appeared earlier in the same passage), making them harder to match by embedding similarity.

---

## Limitations

- **Eval set is auto-generated, not human-annotated.** The "paraphrased" query set was created by asking the LLM to reword each passage into a question — this is a reasonable proxy but not equivalent to real user queries, which are often shorter, more casual, and sometimes ambiguous. A held-out set of manually written questions would strengthen these results.
- **Runs use different generated questions.** The notebook can regenerate paraphrases each time it runs. Use the saved CSV files to inspect the reported run. For a new comparison, save the generated questions and gold titles and use that same set for every retriever.
- **All ablation and comparison metrics use title-level matching** to avoid false negatives introduced by chunking (a correct document retrieved via a different chunk than the one used to build the query previously counted as a miss). This fix was applied retroactively after the first pass surprisingly showed TF-IDF beating embeddings.
- **Small sample sizes** (30–50 queries) limit the statistical confidence of the reported differences.
- **Embedding computed on CPU** — the Kaggle GPU (P100) raised a `CUDA error: no kernel image is available for execution on the device` with the installed PyTorch build, so `sentence-transformers` was forced to `device="cpu"`. This adds latency (~16 minutes to embed 11k chunks) but does not affect result quality.
- **No reranking stage.** A cross-encoder reranker on top of the FAISS candidates would likely improve MRR further, especially for the near-duplicate confusion cases above.
- **Single LLM tested.** All generation and paraphrasing uses Qwen2 7B; results may differ with other models.

---

## Future Work

- Add a cross-encoder reranking stage and measure its effect on MRR.
- Build a small human-annotated eval set (20–30 realistic questions) to validate the LLM-generated paraphrase results.
- Experiment with semantic chunking (sentence/paragraph-aware) instead of fixed-length chunking.
- Try hybrid retrieval (TF-IDF + embedding score fusion), which the verbatim-query results suggest could combine the strengths of both methods.

---

## Acknowledgements

- Dataset: [vuonglsts/vietnam-tourism-v2](https://www.kaggle.com/datasets/vuonglsts/vietnam-tourism-v2) on Kaggle
- Vietnam weather dataset (Kaggle)
- [Ollama](https://ollama.com) for local LLM serving
- [Sentence-Transformers](https://www.sbert.net/) / [bkai-foundation-models/vietnamese-bi-encoder](https://huggingface.co/bkai-foundation-models/vietnamese-bi-encoder)
