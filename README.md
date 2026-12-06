# Assignment 1 – PS24: Building and Evaluating Question Answering Systems (CoQA)

**Course:** AIMLCZG519 – NLP Applications | **Group:** 84 | **Due:** 20 Dec 2026

## Group members and contribution

| # | Name | BITS ID | Contribution |
|---|------|---------|--------------|
| 1 | `<name>` | `<id>` | `<e.g. Pipeline A design and implementation, rank metrics>` |
| 2 | `<name>` | `<id>` | `<e.g. Pipeline B (RAG + Ollama), prompts>` |
| 3 | `<name>` | `<id>` | `<e.g. LLM-as-a-Judge faithfulness and answer relevance>` |
| 4 | `<name>` | `<id>` | `<e.g. analysis, visualisations, report, screenshots>` |

## Deliverables in this zip

| Path | What it is |
|---|---|
| `PartA_Extractive_QA.ipynb` | **Part A.** Extractive QA pipeline (RoBERTa-base-SQuAD2). Produces Top-K ranked candidates with confidence scores and a `<NO ANSWER>` flag. Recall@K, MRR and MAP are implemented from scratch. Includes the Recall@K plot and Critical Analyses 1 and 2. Executed, with all outputs. |
| `PartB_Generative_RAG_QA.ipynb` | **Part B.** RAG pipeline: bge-m3 retrieval, `qwen3:8b` generation through Ollama, and an "Unanswerable" flag. Faithfulness uses an LLM-as-a-Judge (`qwen3.5:9b`). Answer Relevance combines reverse-question similarity, a rubric judge and a redundancy penalty. Also includes a metric stress test and correlation with the human reference. Executed, with all outputs. |
| `reports/` | Both executed notebooks as **PDF and HTML**, readable without Jupyter. |
| `screenshots/` | **Part C.** Screenshots of executed test cases showing inputs and outputs (A1–A7, B1–B8). |
| `Lab_Run_BITS_Virtual_Lab.ipynb` | Short run of both pipelines for the BITS Virtual Lab: environment info, Pipeline A Top-K with no-answer flag, and Pipeline B through Ollama if available. |
| `outputs/partA/` | Top-K candidate lists (`.jsonl`), metric tables, plots, near-miss cases. |
| `outputs/partB/` | Full execution log (context, answer, flag), results CSV, judge traces, stress-test results, human-annotation sheet, LLM call cache. |
| `src/` | Plain-Python (percent-format) sources of the notebooks, the screenshot renderer and the zip packager. |

## Platform

* **BITS CSIS Virtual Lab (Prayogshala):** `<add the screenshot of the lab session or of the issue faced here, as required by the instructions>`
* **Platform actually used:** a local Windows 11 laptop with an NVIDIA RTX 4060 Laptop GPU (8 GB), CUDA 12.6, Python 3.13, PyTorch 2.14, Transformers 5.24, and Ollama 0.40 serving `qwen3:8b`, `qwen3.5:9b` and `bge-m3`.

## How to reproduce

```powershell
pip install torch transformers datasets pandas matplotlib nbconvert ipykernel pillow
ollama pull qwen3:8b; ollama pull qwen3.5:9b; ollama pull bge-m3
jupyter nbconvert --to notebook --execute --inplace PartA_Extractive_QA.ipynb      # ~3 min on GPU
jupyter nbconvert --to notebook --execute --inplace PartB_Generative_RAG_QA.ipynb  # ~1-2 h cold; seconds with outputs/partB/llm_cache.jsonl
python src/make_screenshots.py
python src/make_zip.py      # writes ../84.zip
```

## Key results

### Pipeline A: extractive (RoBERTa-base-SQuAD2, CoQA validation, 6,664 ranked questions)
| Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | MAP |
|---|---|---|---|---|---|
| 0.560 | 0.685 | 0.723 | 0.769 | 0.631 | 0.541 |

* **Diminishing returns:** Recall@K reaches 89 % of its K=10 value by **K = 3**, which is also the Kneedle knee. Each extra candidate adds under 1 pp from K = 7 onward.
  37 % of the remaining misses have abstractive gold answers, which no span list can contain.
* **Low Recall@1 but high MRR:** there are 580 rank-2 near-misses (8.7 %). In these cases the top-1 confidence is low (median 0.07) and the rank-1/rank-2 margin is tiny. The ranking is right but the scores are flat at the top.
  Before calibration, 67 % of near-misses had `<NO ANSWER>` wrongly on top. One scalar null-bias, tuned on the train split, gave +5 pp Recall@1.
  Raw confidence is under-confident (ECE 0.251). Renormalised over the Top-10 it gives ECE 0.073.

### Pipeline B: RAG (bge-m3 → qwen3:8b; judge qwen3.5:9b; 317 questions)
| Faithfulness | Answer Relevance (answered) | "Unanswerable" flag P / R / F1 | Context recall | token-F1 vs gold |
|---|---|---|---|---|
| **0.844** | **0.711** | 0.804 / 0.667 / **0.729** | 0.847 | 0.627 |

* Pipeline B beats Pipeline A on the same 267 questions: F1 0.568 vs 0.403. On yes/no questions it scores 0.789 vs 0.000.
* **Stress test:** the metrics penalise off-topic, circular, redundant and hallucinated answers. The embedding-only relevance score (AR_sim) is *fooled* by circular answers (0.757 vs 0.489 for the original), which is why a rubric judge and a redundancy penalty are combined with it.
* **Correlation with the human gold answers is weak** (Spearman 0.14 for faithfulness, −0.17 for relevance). Grounded and relevant does not mean correct; see notebook §10.

*Note: `outputs/partB/llm_cache.jsonl` in the zip holds every LLM call, so Part B re-runs in minutes without changing a score. Embeddings are recomputed.*
