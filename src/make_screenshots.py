"""Render selected executed notebook cells (code + real outputs) to PNG screenshots via headless Chrome.

Usage:  python src/make_screenshots.py      (run from the submission folder after executing both notebooks)
"""
import subprocess, tempfile, datetime, platform
from pathlib import Path
import nbformat
from nbconvert import HTMLExporter
from PIL import Image, ImageChops

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
OUT = Path("screenshots"); OUT.mkdir(exist_ok=True)

SHOTS = [  # (notebook, unique substring of the code cell, output file, caption)
    ("PartA_Extractive_QA.ipynb", "def show_topk(row", "A1_topk_ranked_candidates.png", "Pipeline A – Top-K ranked candidate lists with confidence scores and NO-ANSWER flag"),
    ("PartA_Extractive_QA.ipynb", "rank_df = all_df[all_df.atype", "A2_rank_metrics_recall_mrr_map.png", "Pipeline A – Recall@K, MRR and MAP (programmatic output)"),
    ("PartA_Extractive_QA.ipynb", "all_df[\"pred\"] = all_df.apply", "A3_qa_scores_no_answer_flag.png", "Pipeline A – EM/F1 and no-answer flag precision/recall"),
    ("PartA_Extractive_QA.ipynb", "def recall_curve(df)", "A4_recall_at_k_plot.png", "Pipeline A – Recall@K vs K (1..10) and marginal gains"),
    ("PartA_Extractive_QA.ipynb", "near = ans[ans.first_rel_rank == 2]", "A5_low_recall1_high_mrr_cases.png", "Pipeline A – Low Recall@1 / high MRR cases"),
    ("PartA_Extractive_QA.ipynb", "def ece(conf, correct", "A6_calibration_reliability.png", "Pipeline A – calibration (reliability diagram, ECE)"),
    ("PartA_Extractive_QA.ipynb", "CUSTOM_PASSAGE =", "A7_custom_test_cases.png", "Pipeline A – custom test cases (inputs and outputs)"),
    ("PartB_Generative_RAG_QA.ipynb", "def log_item(r", "B1_execution_log_context_answers_flags.png", "Pipeline B – execution log: context, generated answer, Unanswerable flag"),
    ("PartB_Generative_RAG_QA.ipynb", "eval_df[\"pred\"] = np.where", "B2_reference_scores_unanswerable_flag.png", "Pipeline B – reference scores and Unanswerable flag"),
    ("PartB_Generative_RAG_QA.ipynb", "def faithfulness(context", "B3_faithfulness_llm_judge.png", "Pipeline B – Faithfulness via LLM-as-a-Judge (trace)"),
    ("PartB_Generative_RAG_QA.ipynb", "eval_df = answer_relevance(eval_df)", "B4_answer_relevance.png", "Pipeline B – Answer Relevance computation"),
    ("PartB_Generative_RAG_QA.ipynb", "final = pd.concat(", "B5_final_scores.png", "Pipeline B – final Faithfulness and Answer Relevance scores"),
    ("PartB_Generative_RAG_QA.ipynb", "st = stress_df.groupby(\"variant\")", "B6_metric_stress_test.png", "Pipeline B – metric stress test"),
    ("PartB_Generative_RAG_QA.ipynb", "corr = []", "B7_correlation_with_human_reference.png", "Pipeline B – correlation with human reference"),
    ("PartB_Generative_RAG_QA.ipynb", "CUSTOM_PASSAGE =", "B8_custom_test_cases.png", "Pipeline B – custom test cases (inputs and outputs)"),
    ("PartA_Extractive_QA.ipynb", "def relevance_vector_multi", "A8_four_human_references.png", "Pipeline A – evaluation against four human answers and human ceiling"),
    ("PartA_Extractive_QA.ipynb", "def evidence_relevance", "A9_yes_no_evidence_level.png", "Pipeline A – yes/no questions at evidence level (all 7,983 questions)"),
    ("PartA_Extractive_QA.ipynb", "def cluster_bootstrap", "A10_bootstrap_confidence_intervals.png", "Pipeline A – story-clustered bootstrap 95% confidence intervals"),
    ("PartB_Generative_RAG_QA.ipynb", "def coqa_loo_f1", "B9_four_annotators_contested_unknowns.png", "Pipeline B – four-annotator reference, human ceiling, contested unknowns"),
    ("PartB_Generative_RAG_QA.ipynb", "def cluster_bootstrap", "B10_bootstrap_confidence_intervals.png", "Pipeline B – story-clustered bootstrap 95% confidence intervals"),
    ("PartA_Extractive_QA.ipynb", "AUDIT_SYSTEM =", "A11_adversarial_label_audit.png", "Pipeline A – label audit of the synthetic unanswerable questions"),
    ("PartA_Extractive_QA.ipynb", "def diversify(", "A12_overlap_suppressed_topk.png", "Pipeline A – Recall@K with near-duplicate spans suppressed"),
    ("PartB_Generative_RAG_QA.ipynb", "abst = eval_df[eval_df.unanswerable_flag]", "B11_abstentions_vs_full_story.png", "Pipeline B – abstentions re-judged against the full story"),
    ("PartB_Generative_RAG_QA.ipynb", "nat[\"abstain_A\"]", "B12_pipeline_A_vs_B_matched.png", "Pipeline A vs B – gap by answer type and matched flag measures"),
    ("PartB_Generative_RAG_QA.ipynb", "def run_turn(", "B13_history_conditions.png", "Pipeline B – gold vs own vs no history, and like-for-like comparison with A"),
]

def trim(path, pad=20):
    im = Image.open(path).convert("RGB")
    bg = Image.new("RGB", im.size, (255, 255, 255))
    bbox = ImageChops.difference(im, bg).getbbox()
    if bbox:
        im.crop((0, 0, im.width, min(im.height, bbox[3] + pad))).save(path)

import os
if os.environ.get("ONLY"):
    SHOTS = [s for s in SHOTS if s[2].startswith(tuple(os.environ["ONLY"].split(",")))]
exporter = HTMLExporter(template_name="lab")
for nb_name, marker, fname, caption in SHOTS:
    nb = nbformat.read(nb_name, as_version=4)
    cells = [c for c in nb.cells if c.cell_type == "code" and marker in c.source]
    assert len(cells) == 1, (nb_name, marker, len(cells))
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    mini = nbformat.v4.new_notebook(metadata=nb.metadata)
    mini.cells = [nbformat.v4.new_markdown_cell(f"### {caption}\n`{nb_name}` — executed output — rendered {stamp} on {platform.node()}"), cells[0]]
    html, _ = exporter.from_notebook_node(mini)
    html = html.replace("</head>", "<style>body{width:1500px} .jp-OutputArea-output pre{font-size:12px}</style></head>")
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as f:
        f.write(html)
    png = (OUT / fname).resolve()
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--screenshot={png}",
                    "--window-size=1550,6000", "--virtual-time-budget=3000", Path(f.name).as_uri()],
                   check=True, capture_output=True)
    trim(png)
    print("saved", png.name, Image.open(png).size)
