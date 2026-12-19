# Assignment 1 – PS24: Building and Evaluating Question Answering Systems (CoQA)

**Course:** AIMLCZG519 – NLP Applications | **Group:** 84 | **Due:** 20 Dec 2026

## Group members and contribution

| # | Name | BITS ID | Contribution |
|---|------|---------|--------------|
| 1 | GANGAM SHUBA NANDINI | 2025ab05154 | 100 % |
| 2 | GANGERA TUSHAR KANTIBHAI DAYABEN | 2025aa05368 | 100 % |
| 3 | SINGH PRITESH SANJAY POONAM | 2025aa05710 | 100 % |
| 4 | AKANKSHA PARMAR | 2025aa05350 | 100 % |

## Deliverables in this zip

| Path | What it is |
|---|---|
| `PartA_Extractive_QA.ipynb` | **Part A.** Extractive QA pipeline (RoBERTa-base-SQuAD2). Produces Top-K ranked candidates with confidence scores and a `<NO ANSWER>` flag. Recall@K, MRR and MAP are implemented from scratch. Includes the Recall@K plot and Critical Analyses 1 and 2. Executed, with all outputs. |
| `PartB_Generative_RAG_QA.ipynb` | **Part B.** RAG pipeline: bge-m3 retrieval, `qwen3:8b` generation through Ollama, and an "Unanswerable" flag. Faithfulness uses an LLM-as-a-Judge (`qwen3.5:9b`). Answer Relevance combines reverse-question similarity, a rubric judge and a redundancy penalty. Also includes a metric stress test and correlation with the human reference. Executed, with all outputs. |
| `reports/` | Both executed notebooks as **PDF and HTML**, readable without Jupyter. |
| `screenshots/` | **Part C.** Screenshots of executed test cases showing inputs and outputs (A1–A12, B1–B13), of the BITS CSIS Virtual Lab (C1–C9), and of the local PC used for Part B (D1). |
| `Lab_Run_BITS_Virtual_Lab.ipynb` | Short run of both pipelines for the BITS Virtual Lab: environment info, Pipeline A Top-K with no-answer flag, and Pipeline B through Ollama if available. |
| `outputs/partA/` | Top-K candidate lists (`.jsonl`), metric tables, plots, near-miss cases, the label audit of the synthetic questions, and its LLM call cache. |
| `outputs/partB/` | Full execution log (context, answer, flag), results CSV, judge traces, stress-test results, bootstrap confidence intervals, and the LLM call cache. |
| `src/` | Plain-Python (percent-format) sources of the notebooks, the screenshot renderer and the zip packager. |

## Platform

* **BITS CSIS Virtual Lab (Prayogshala):** Pipeline A was run end to end in the lab's Jupyter (`screenshots/C1`–`C8`). The lab machine has no usable GPU, so the run used the CPU in full precision; small numerical differences from the fp16 GPU run change the null-bias α picked by the tolerance rule (0.0126 in the lab vs 0.02 in the submitted notebook) and therefore shift a few counts slightly (e.g. 546 vs 580 rank-2 near-misses). Pipeline B could not be run in the lab: `nvidia-smi` cannot reach an NVIDIA driver and Ollama is not installed (`screenshots/C9`), and an 8–9B LLM generator and judge are impractical on CPU. As the instructions allow, Part B was run on the platform below.
* **Platform used for the submitted notebooks** (`screenshots/D1`): a local Windows 11 laptop with an NVIDIA RTX 4060 Laptop GPU (8 GB), CUDA 12.6, Python 3.13, PyTorch 2.14, Transformers 5.24, and Ollama 0.40 serving `qwen3:8b`, `qwen3.5:9b` and `bge-m3`.

## How to reproduce

```powershell
pip install torch transformers datasets pandas matplotlib nbconvert ipykernel pillow
ollama pull qwen3:8b; ollama pull qwen3.5:9b; ollama pull bge-m3
jupyter nbconvert --to notebook --execute --inplace PartA_Extractive_QA.ipynb      # ~20 min on GPU; the label audit needs Ollama unless outputs/partA/llm_cache.jsonl is present
jupyter nbconvert --to notebook --execute --inplace PartB_Generative_RAG_QA.ipynb  # ~1-2 h cold; seconds with outputs/partB/llm_cache.jsonl
python src/make_screenshots.py
python src/make_zip.py      # writes ../84.zip
```

## Key results

### Pipeline A: extractive (RoBERTa-base-SQuAD2, CoQA validation, 6,664 ranked questions)
| Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | MAP |
|---|---|---|---|---|---|
| 0.560 | 0.685 | 0.723 | 0.769 | 0.631 | 0.541 |
| ±0.015 | ±0.013 | ±0.013 | ±0.012 | ±0.013 | ±0.011 |

*Second row: half-width of the story-clustered bootstrap 95 % confidence interval. Natural questions only (no synthetic items): Recall@1 0.555, MRR 0.627.*

* **Single-turn reader:** a train-split ablation chose H = 0 (history hurts this SQuAD-trained model), so Pipeline A answers each question on its own.
* **No-answer flag:** on natural CoQA it fires on 10.5 % of answerable questions and catches 31 % of unknowns (precision 0.025, because only 0.8 % of questions are unknown). With the 300 synthetic questions, P / R / F1 is 0.210 / 0.602 / 0.312. An LLM label audit verified 267 of the 300 synthetic questions as truly unanswerable.
* **Calibration is not an artefact of the synthetic set:** the null-bias gain is larger on natural questions alone (+6.2 pp Recall@1, 95 % CI +5.5 to +6.9).
* **Against all four human annotators** (official CoQA file), every metric rises 7–8 pp: Recall@1 0.639, MRR 0.705. Span F1 is 0.608 against a human agreement ceiling of 0.884.
* **All 7,983 questions are covered:** with yes/no scored at evidence level (Recall@1 0.508), Recall@1 is 0.545 and MRR 0.619. Counting yes/no as misses, Recall@1 is 0.443 and top-1 F1 is 0.420.
* **Near-duplicates lower MAP rather than inflate it:** counting each distinct answer once raises MAP from 0.541 to 0.621.

* **Diminishing returns:** Recall@K reaches 89 % of its K=10 value by **K = 3**, which is also the Kneedle knee. Each extra candidate adds under 1 pp from K = 7 onward.
  37 % of the remaining misses have abstractive gold answers, which no span list can contain. Suppressing overlapping spans helps at small K (Recall@3 0.700) but does not lift the 0.77 ceiling.
* **Low Recall@1 but high MRR:** there are 580 rank-2 near-misses (8.7 %). In these cases the top-1 confidence is low (median 0.07) and the rank-1/rank-2 margin is tiny. The ranking is right but the scores are flat at the top.
  Before calibration, 67 % of near-misses had `<NO ANSWER>` wrongly on top. One scalar null-bias, tuned on the train split, gave +5 pp Recall@1.
  Raw confidence is under-confident (ECE 0.251). Renormalised over the Top-10 it gives ECE 0.073.

### Pipeline B: RAG (bge-m3 → qwen3:8b; judge qwen3.5:9b; 267 natural CoQA questions + 50 synthetic)
| Set | Faithfulness | Answer Relevance (answered) | "Unanswerable" flag P / R / F1 | token-F1 vs gold |
|---|---|---|---|---|
| **Natural CoQA, 267 (headline)** | **0.835** (0.788–0.879) | **0.793** (0.769–0.815) | 0.620 / 0.463 / **0.530** | 0.568 |
| all 317, incl. 50 synthetic | 0.844 | 0.791 | 0.804 / 0.667 / 0.729 | 0.627 |

*Brackets: story-clustered bootstrap 95 % confidence intervals. Context recall of the retriever is 0.847.*

* **Pipeline A vs B on the same 267 questions:** F1 0.403 vs 0.568 (+0.166, CI +0.098 to +0.232). 68 % of the gap comes from yes/no questions, which A cannot answer. On span questions the difference is not significant, even with identical inputs (no history). On matched measures, the two "unanswerable" flags abstain on answerable questions at similar rates (0.120 vs 0.095), and B finds more natural unknowns (recall 0.463 vs 0.313).
* **History:** replaying every conversation with the system's own earlier answers instead of the gold ones changes F1 by only −0.012 (CI −0.054 to +0.029).
* **Abstentions:** judged against the retrieved chunks, 90 % of false abstentions look justified; against the full story only 63 % do. Retrieval misses cause most false abstentions.
* **Contested "unanswerable" labels:** for 54 of 67 such questions, another human annotator did give an answer. When all four annotators agree, the system abstains 85 % of the time.
* **Stress test:** the metrics penalise off-topic, circular, redundant and hallucinated answers. The embedding-only relevance score (AR_sim) is *fooled* by circular answers (0.757 vs 0.489 for the original), which is why a rubric judge and a redundancy penalty are combined with it.
* **Correlation with a human-correctness proxy is weak** (Spearman 0.14 for faithfulness, 0.07 for relevance; neither significant), and it stays weak against all four annotators. Grounded and relevant does not mean correct. Bare "Yes"/"No" answers are scored by the rubric only, because reverse-question similarity is undefined for them; see notebook §6 and §10.

*Note: `outputs/partB/llm_cache.jsonl` in the zip holds every LLM call, so Part B re-runs in minutes without changing a score. Embeddings are recomputed.*
