# %% [markdown]
# # Assignment 1 (PS24) — Part A: Extractive QA Pipeline & Rank-Aware Evaluation
# **Group 84** · AIMLCZG519 NLP Applications
#
# | # | Name | BITS ID | Contribution |
# |---|------|---------|--------------|
# | 1 | GANGAM SHUBA NANDINI | 2025ab05154 | 100 % |
# | 2 | GANGERA TUSHAR KANTIBHAI DAYABEN | 2025aa05368 | 100 % |
# | 3 | SINGH PRITESH SANJAY POONAM | 2025aa05710 | 100 % |
# | 4 | AKANKSHA PARMAR | 2025aa05350 | 100 % |
#
#
# **Dataset:** `stanfordnlp/coqa` (validation split: 500 stories, 7,983 conversational questions, 5 domains)
# **Model:** `deepset/roberta-base-squad2`, an encoder-only RoBERTa-base fine-tuned on SQuAD 2.0, so it has a learned *no-answer* head
# **Hardware:** local NVIDIA RTX 4060 Laptop GPU (8 GB, CUDA 12.6, fp16 inference)
#
# ## Pipeline A architecture
#
# ```
#  CoQA turn t ──► Query builder ──► RoBERTa-SQuAD2 encoder ──► start / end logits ──► Span decoder ──► Top-K ranked list
#  (story, Q_t,     (last H gold      (max_len 384, stride 128   (per sliding window)   (n-best 20x20,    (text, confidence,
#   history)         Q/A turns + Q_t)   sliding windows)                               ≤30 tokens,        no-answer flag)
#                                                                                      + [CLS] null span)
# ```
#
# * **Conversational input.** CoQA questions are context-dependent ("*Where did **she** live?*"), so the query is the
#   last *H* gold question/answer turns followed by the current question. *H* is chosen by an ablation on the **train** split, so no validation data is used to pick it.
#   **The ablation picks H = 0** (§4): history text hurts this SQuAD-trained reader. The final Pipeline A is therefore a **single-turn** reader that
#   answers each question on its own; it does not resolve "*she*" or "*and then?*" from earlier turns. Because it uses no history, its scores are the same
#   whether earlier answers are gold or its own. The conversational part of CoQA is left to Pipeline B.
# * **Candidate scoring.** For each window, start and end logits are soft-maxed over the context tokens plus `[CLS]`.
#   A span's confidence is $P(\text{span}) = p_{start}(i)\,p_{end}(j)$ and the no-answer confidence is $p_{start}(0)\,p_{end}(0)$.
#   Spans with the same normalised text are de-duplicated, keeping the maximum score.
# * **Unanswerable handling.** The `[CLS]` *null* candidate is ranked **together with** the span candidates. If it ranks first,
#   the system emits the explicit flag **`<NO ANSWER>`**, which maps to CoQA's `unknown`.
# * **Output.** For every question, a ranked list of the Top-K (K = 10) candidates with confidence scores.

# %%
import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_VERBOSITY"] = "error"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
import warnings
warnings.filterwarnings("ignore")
import re, json, math, string, random, time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
from transformers.utils import logging as hf_logging
import datasets
datasets.utils.logging.set_verbosity_error(); datasets.disable_progress_bars()
hf_logging.set_verbosity_error(); hf_logging.disable_progress_bar()
pd.set_option("display.max_colwidth", 80)
pd.set_option("display.width", 200)

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "deepset/roberta-base-squad2"
TOP_K = 10               # length of the ranked candidate list
N_BEST = 20              # start/end indices considered per window
MAX_ANSWER_TOKENS = 30
MAX_LEN, STRIDE = 384, 128
F1_REL_THRESHOLD = 0.5   # a candidate is "relevant" if token-F1(candidate, gold) >= 0.5
NO_ANSWER = "<NO ANSWER>"
N_ADVERSARIAL = 300      # synthetic unanswerable questions (question paired with a foreign story)
N_KEEP = 30              # candidates kept before the final re-ranking/truncation to TOP_K

OUT = Path("outputs/partA"); OUT.mkdir(parents=True, exist_ok=True)
print("torch", torch.__version__, "| device:", DEVICE, "|", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")

# %% [markdown]
# ## 1. Data loading and flattening
# Each CoQA story contains about 15 conversational turns. We flatten them into one row per question and keep the gold history.
# Answer types: **span** (free-form text, usually a near-verbatim passage span), **yes/no**, and **unknown** (unanswerable).

# %%
def normalize_answer(s: str) -> str:
    """Official CoQA/SQuAD normalisation: lower-case, strip punctuation and articles, collapse whitespace."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())

def answer_type(a: str) -> str:
    n = normalize_answer(a)
    if n in ("unknown", "unknow"): return "unknown"
    if n in ("yes", "no"): return "yes/no"
    return "span"

def flatten(split):
    rows = []
    for sid, ex in enumerate(split):
        qs, ans = ex["questions"], ex["answers"]
        for t, (q, a, s, e) in enumerate(zip(qs, ans["input_text"], ans["answer_start"], ans["answer_end"])):
            hist = [(qs[i], ans["input_text"][i]) for i in range(t)]
            rows.append(dict(story_id=sid, turn=t + 1, source=ex["source"], story=ex["story"], question=q,
                             answer=a, rationale_start=s, rationale_end=e, history=hist, atype=answer_type(a),
                             verbatim=normalize_answer(a) in normalize_answer(ex["story"])))
    return pd.DataFrame(rows)

coqa = load_dataset("stanfordnlp/coqa")
val_df = flatten(coqa["validation"])
print(f"validation: {val_df.story_id.nunique()} stories, {len(val_df)} questions")
display(val_df.groupby(["source", "atype"]).size().unstack(fill_value=0))
print("Share of 'span' answers that appear verbatim in the story:",
      round(val_df[val_df.atype == "span"].verbatim.mean(), 3))

# %% [markdown]
# ### 1.1 Synthetic unanswerable questions (adversarial set)
# Only 67 of the 7,983 validation questions (0.8 %) are naturally unanswerable, which is too few to stress-test the
# no-answer flag. We therefore build **300 adversarial unanswerable questions**: an answerable *span* question is paired
# with a story from a **different domain**, with no history, and its gold answer becomes `unknown`. This follows the SQuAD 2.0 idea of plausible but unanswerable questions.

# %%
def make_adversarial(df, n, seed):
    """Pair n answerable span questions with a random story from a different domain -> gold = unknown."""
    rng = np.random.default_rng(seed)
    by_src = {s: g.drop_duplicates("story_id")[["story_id", "story"]].values.tolist() for s, g in df.groupby("source")}
    pool = df[(df.atype == "span") & (df.turn > 1)].sample(n, random_state=seed)
    rows = []
    for _, r in pool.iterrows():
        other_src = rng.choice([s for s in by_src if s != r.source])
        sid, story = by_src[other_src][rng.integers(len(by_src[other_src]))]
        rows.append(dict(story_id=sid, turn=0, source=f"adv:{other_src}", story=story, question=r.question,
                         answer="unknown", rationale_start=-1, rationale_end=-1, history=[], atype="unknown", verbatim=False))
    return pd.DataFrame(rows)

adv_df = make_adversarial(val_df, N_ADVERSARIAL, SEED)
adv_df["refs"] = [["unknown"]] * len(adv_df)
adv_df[["source", "question", "answer"]].head(5)

# %% [markdown]
# **Are the synthetic questions really unanswerable? (label audit)** Pairing a question with a foreign story does not guarantee that the story lacks an
# answer: a generic question such as "*Where did they go?*" may still be answerable there. Every adversarial item is therefore checked by an LLM judge
# (`qwen3.5:9b` through a local Ollama server, temperature 0, cached in `outputs/partA/llm_cache.jsonl`). The judge is told to be **lenient**: it may resolve
# pronouns to the passage's main characters and must mark the question ANSWERABLE whenever the passage states a specific answer. Items it marks
# answerable are kept in the set but reported separately; §6 gives results on the **verified** items as well.

# %%
import urllib.request, hashlib
OLLAMA, AUDIT_MODEL = "http://127.0.0.1:11434", "qwen3.5:9b"
LLM_CACHE = OUT / "llm_cache.jsonl"
_cache = {}
if LLM_CACHE.exists():
    for line in open(LLM_CACHE, encoding="utf-8"):
        d = json.loads(line); _cache[d["key"]] = d["value"]

def chat(model, system, user, schema, num_ctx=4096):
    body = {"model": model, "stream": False, "think": False, "keep_alive": "10m", "format": schema,
            "options": {"temperature": 0, "seed": SEED, "num_ctx": num_ctx, "num_predict": 256},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    k = hashlib.sha1(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if k not in _cache:
        req = urllib.request.Request(OLLAMA + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        _cache[k] = json.loads(urllib.request.urlopen(req, timeout=900).read())["message"]["content"]
        with open(LLM_CACHE, "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": k, "value": _cache[k]}, ensure_ascii=False) + "\n")
    return json.loads(_cache[k])

AUDIT_SYSTEM = "You check reading-comprehension questions for answerability. You use only the passage, never outside knowledge."
AUDIT_SCHEMA = {"type": "object", "properties": {"reasoning": {"type": "string"}, "answer": {"type": "string"},
                "verdict": {"type": "string", "enum": ["ANSWERABLE", "NOT_ANSWERABLE"]}}, "required": ["reasoning", "answer", "verdict"]}
def audit_prompt(story, question):
    return f"""PASSAGE:
{story}

QUESTION: {question}

This question was written for a different passage. Decide whether THIS passage nevertheless contains a specific answer a careful reader
would give. Be lenient: if a pronoun (he, she, they, it) can be read as the passage's main character or topic and the passage then states
an answer, the question is ANSWERABLE. Answer NOT_ANSWERABLE only if the passage does not state an answer. Give a one-sentence reasoning,
then the answer quoted from the passage (empty if none), then the verdict. Return JSON."""

def audit(df):
    out = [chat(AUDIT_MODEL, AUDIT_SYSTEM, audit_prompt(s, q), AUDIT_SCHEMA) for s, q in zip(df.story, df.question)]
    try:   # unload the judge to free GPU memory
        urllib.request.urlopen(urllib.request.Request(OLLAMA + "/api/generate", data=json.dumps({"model": AUDIT_MODEL, "keep_alive": 0}).encode(),
                                                      headers={"Content-Type": "application/json"}), timeout=60).read()
    except OSError:
        pass
    return [o["verdict"] == "NOT_ANSWERABLE" for o in out], [o["answer"] for o in out]

adv_df["verified_unanswerable"], adv_df["audit_answer"] = audit(adv_df)
print(f"Label audit: {adv_df.verified_unanswerable.sum()} of {len(adv_df)} adversarial questions verified unanswerable "
      f"({adv_df.verified_unanswerable.mean():.1%}); {(~adv_df.verified_unanswerable).sum()} judged answerable in the foreign story.")
display(adv_df[~adv_df.verified_unanswerable][["source", "question", "audit_answer"]].head(8))
adv_df[["source", "story_id", "question", "verified_unanswerable", "audit_answer"]].to_csv(OUT / "adversarial_label_audit.csv", index=False)

# %% [markdown]
# ### 1.2 Three more human answers per question (official CoQA development file)
# The Hugging Face copy keeps one gold answer per question. The official CoQA development file has **three more independent human
# answers** per question, which the official CoQA scorer uses. We load them for multi-reference evaluation (§6.2). The file lines up one-to-one with the
# Hugging Face split: the same 500 stories, questions and turn ids, which the assertion below checks.

# %%
COQA_DEV_URL = "https://downloads.cs.stanford.edu/nlp/data/coqa/coqa-dev-v1.0.json"
COQA_DEV = Path.home() / ".cache" / "coqa_official" / "coqa-dev-v1.0.json"
if not COQA_DEV.exists():
    COQA_DEV.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(COQA_DEV_URL, COQA_DEV)
official = json.load(open(COQA_DEV, encoding="utf-8"))["data"]
assert [o["story"] for o in official] == list(coqa["validation"]["story"]), "official dev file does not align with the HF split"
extra = {(sid, t + 1): [o["additional_answers"][k][t]["input_text"] for k in sorted(o["additional_answers"])]
         for sid, o in enumerate(official) for t in range(len(o["questions"]))}
val_df["refs"] = [[a] + extra[(s_, t)] for a, s_, t in zip(val_df.answer, val_df.story_id, val_df.turn)]
unk_refs = val_df[val_df.atype == "unknown"].refs
contested = unk_refs.map(lambda r: any(answer_type(x) != "unknown" for x in r[1:])).sum()
print(f"Loaded 4 human answers for all {len(val_df)} questions.")
print(f"Of the {len(unk_refs)} questions labelled 'unknown', {contested} ({contested/len(unk_refs):.0%}) have at least one other "
      f"annotator who DID give an answer: the unanswerable label is often contested.")
val_df[["question", "refs"]].head(4)

# %% [markdown]
# ## 2. The extractive model and the Top-K span decoder

# %%
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForQuestionAnswering.from_pretrained(MODEL_NAME).to(DEVICE).eval()
if DEVICE == "cuda":
    model.half()
print(f"{MODEL_NAME}: {sum(p.numel() for p in model.parameters())/1e6:.1f}M parameters")

def softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()

def build_query(question, history, n_turns):
    turns = history[-n_turns:] if n_turns > 0 else []
    return " ".join([f"{q} {a}" for q, a in turns] + [question]).strip()

@torch.no_grad()
def extract_topk(queries, contexts, keep=N_KEEP, n_best=N_BEST, batch_size=64):
    """Return, for each (query, context), a ranked list of the best `keep` span candidates plus the null candidate:
    dicts with text, confidence = p_start * p_end, is_null flag and character offsets."""
    enc = tok(queries, contexts, truncation="only_second", max_length=MAX_LEN, stride=STRIDE,
              return_overflowing_tokens=True, return_offsets_mapping=True, padding="max_length")
    smap, n_feat = enc["overflow_to_sample_mapping"], len(enc["input_ids"])
    S, E = [], []
    for i in range(0, n_feat, batch_size):
        ids = torch.tensor(enc["input_ids"][i:i + batch_size], device=DEVICE)
        am = torch.tensor(enc["attention_mask"][i:i + batch_size], device=DEVICE)
        out = model(input_ids=ids, attention_mask=am)
        S.append(out.start_logits.float().cpu().numpy()); E.append(out.end_logits.float().cpu().numpy())
    S, E = np.concatenate(S), np.concatenate(E)

    acc = [dict(spans={}, null=None) for _ in queries]
    for f in range(n_feat):
        k = smap[f]
        seq_ids, offsets = enc.sequence_ids(f), enc["offset_mapping"][f]
        ctx_mask = np.array([sid == 1 for sid in seq_ids])
        valid = ctx_mask.copy(); valid[0] = True                       # context tokens + [CLS]
        p_s = softmax(np.where(valid, S[f], -1e4)); p_e = softmax(np.where(valid, E[f], -1e4))
        null_p = float(p_s[0] * p_e[0])
        acc[k]["null"] = null_p if acc[k]["null"] is None else min(acc[k]["null"], null_p)
        ctx_idx = np.where(ctx_mask)[0]
        top_s = ctx_idx[np.argsort(-p_s[ctx_idx])[:n_best]]
        top_e = ctx_idx[np.argsort(-p_e[ctx_idx])[:n_best]]
        for a in top_s:
            for b in top_e:
                if b < a or b - a + 1 > MAX_ANSWER_TOKENS:
                    continue
                st, en = offsets[a][0], offsets[b][1]
                text = contexts[k][st:en].strip()
                if not text:
                    continue
                p = float(p_s[a] * p_e[b])
                key = normalize_answer(text) or text.lower()
                if key not in acc[k]["spans"] or p > acc[k]["spans"][key]["confidence"]:
                    acc[k]["spans"][key] = dict(text=text, confidence=p, is_null=False, char_start=int(st), char_end=int(en))
    ranked = []
    for r in acc:
        spans = sorted(r["spans"].values(), key=lambda c: -c["confidence"])[:keep]
        cands = spans + [dict(text=NO_ANSWER, confidence=r["null"], is_null=True, char_start=-1, char_end=-1)]
        cands.sort(key=lambda c: -c["confidence"])
        ranked.append(cands)
    return ranked

def rank_with_null_bias(cands, alpha=1.0, k=TOP_K):
    """Final ranking: scale the no-answer confidence by alpha (alpha=1 -> raw model), re-sort, truncate to Top-K."""
    out = [dict(c, confidence=c["confidence"] * alpha) if c["is_null"] else c for c in cands]
    return sorted(out, key=lambda c: -c["confidence"])[:k]

def run_pipeline_a(df, n_turns, chunk=256):
    queries = [build_query(q, h, n_turns) for q, h in zip(df.question, df.history)]
    out = []
    for i in range(0, len(df), chunk):
        out += extract_topk(queries[i:i + chunk], df.story.tolist()[i:i + chunk])
    return queries, out

# quick smoke test on the first turn of the first validation story
q, c = run_pipeline_a(val_df.head(2), n_turns=2)
for cand in rank_with_null_bias(c[1])[:5]:
    print(f"{cand['confidence']:.4f}  {cand['text']}")

# %% [markdown]
# ## 3. Evaluation metrics, implemented from scratch
#
# **Relevance judgement.** Gold CoQA answers are free-form, so an exact string match is too strict. A candidate $c$ is **relevant**
# to gold answer $g$ when $\text{F1}_{tok}(c,g) \ge 0.5$, using the official CoQA token-F1 after normalisation. When the gold answer is `unknown`,
# only the `<NO ANSWER>` candidate is relevant. §7.1 tests how sensitive the results are to this threshold, and §6.2 repeats the evaluation against all four human answers.
#
# Let $Q$ be the evaluated questions, $\text{rel}_q(k)\in\{0,1\}$ the relevance of the candidate at rank $k$, and $R_q$ the gold answer set.
#
# **Recall@K**, the share of gold answers found in the top K:
# $$\text{Recall@}K=\frac{1}{|Q|}\sum_{q\in Q}\frac{|R_q\cap \text{Top}K_q|}{|R_q|}$$
# CoQA has one gold answer per question ($|R_q|=1$), so this equals the **hit rate**: the share of questions whose answer is retrieved in the top K.
#
# **Mean Reciprocal Rank**, where $\text{rank}_q$ is the first relevant position and the term is 0 if nothing relevant is in the top K:
# $$\text{MRR}=\frac{1}{|Q|}\sum_{q\in Q}\frac{1}{\text{rank}_q}$$
#
# **Mean Average Precision**, where $N_q$ is the number of relevant candidates in the top K and $\text{AP}_q=0$ when $N_q=0$:
# $$\text{MAP}=\frac{1}{|Q|}\sum_{q\in Q}\text{AP}_q,\qquad \text{AP}_q=\frac{1}{N_q}\sum_{k=1}^{K}P@k\cdot \text{rel}_q(k)$$
# Several candidates can be relevant at once, for example "*in a barn*" and "*a barn near a farm house*", so MAP differs from MRR only when the list contains several relevant candidates.

# %%
def token_f1(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)

def relevance_vector(cands, gold, threshold=F1_REL_THRESHOLD):
    if answer_type(gold) == "unknown":
        return [int(c["is_null"]) for c in cands]
    return [int((not c["is_null"]) and token_f1(c["text"], gold) >= threshold) for c in cands]

def recall_at_k(rels, k, n_gold=1):
    """Fraction of the gold answers recovered in the top-k (single gold answer => hit@k)."""
    return min(sum(rels[:k]), n_gold) / n_gold if n_gold else 0.0

def reciprocal_rank(rels, k=None):
    for i, r in enumerate(rels[:k] if k else rels, start=1):
        if r:
            return 1.0 / i
    return 0.0

def average_precision(rels, k=None):
    rels = rels[:k] if k else rels
    hits, s = 0, 0.0
    for i, r in enumerate(rels, start=1):
        if r:
            hits += 1
            s += hits / i          # P@i at each relevant position
    return s / hits if hits else 0.0

def mean_metrics(rel_lists, k=TOP_K):
    return dict(**{f"Recall@{j}": np.mean([recall_at_k(r, j) for r in rel_lists]) for j in (1, 3, 5, 10)},
                MRR=np.mean([reciprocal_rank(r, k) for r in rel_lists]),
                MAP=np.mean([average_precision(r, k) for r in rel_lists]),
                N=len(rel_lists))

# ---- unit tests on hand-computed toy rankings ----
assert recall_at_k([0, 0, 1, 0], 2) == 0 and recall_at_k([0, 0, 1, 0], 3) == 1
assert reciprocal_rank([0, 0, 1, 0]) == 1 / 3 and reciprocal_rank([0, 0, 0]) == 0
assert math.isclose(average_precision([1, 0, 1, 0]), (1 / 1 + 2 / 3) / 2)
assert math.isclose(average_precision([0, 1, 1]), (1 / 2 + 2 / 3) / 2)
assert math.isclose(token_f1("in a barn", "a barn near the farm"), 2 * (1/2) * (1/3) / (1/2 + 1/3))
print("metric unit tests passed")

# %% [markdown]
# ## 4. Choosing the conversational history length *H* (ablation on the **train** split)

# %%
train_dev = flatten(coqa["train"].select(range(60)))
train_dev = train_dev[train_dev.atype != "yes/no"].reset_index(drop=True)
abl = []
for H in [0, 1, 2, 3]:
    _, c = run_pipeline_a(train_dev, n_turns=H)
    rels = [relevance_vector(rank_with_null_bias(cc), g) for cc, g in zip(c, train_dev.answer)]
    abl.append(dict(H=H, **mean_metrics(rels)))
abl = pd.DataFrame(abl).round(4)
display(abl)
HISTORY_TURNS = int(abl.sort_values("MRR", ascending=False).iloc[0].H)
print("Selected history length H =", HISTORY_TURNS)

# %% [markdown]
# ### 4.1 Calibrating the no-answer score (tuned on the **train** split)
# Uncalibrated, the SQuAD 2.0 null head abstains on **28 %** of answerable CoQA questions. CoQA questions are elliptical
# ("*and in Canada?*") and fall outside the SQuAD 2.0 distribution. The standard SQuAD 2.0 remedy is a *null-score threshold*, which we
# implement as one multiplicative bias $\alpha$ on the null confidence: $\tilde p_{null}=\alpha\,p_{null}$. $\alpha$ is chosen to maximise top-1
# token-F1 on a **train** dev set (200 stories). That set includes adversarial unanswerables in the same proportion as the evaluation set, so the
# validation data never influences the choice. Near the optimum the F1 curve is flat, so a **tolerance rule** picks the largest $\alpha$
# (the most abstention-friendly) whose F1 is within 0.5 pp of the best.

# %%
calib_nat = flatten(coqa["train"].select(range(60, 260)))
calib_nat = calib_nat[calib_nat.atype != "yes/no"].reset_index(drop=True)
calib_adv = make_adversarial(calib_nat, int(round(len(calib_nat) * N_ADVERSARIAL / (val_df.atype != "yes/no").sum())), SEED + 1)
_, calib_nat["cands_full"] = run_pipeline_a(calib_nat, HISTORY_TURNS)
_, calib_adv["cands_full"] = run_pipeline_a(calib_adv, 0)
calib = pd.concat([calib_nat, calib_adv], ignore_index=True)

def top1_f1(cands_full, golds, alpha):
    f = []
    for c, g in zip(cands_full, golds):
        top = rank_with_null_bias(c, alpha, 1)[0]
        f.append(token_f1("unknown" if top["is_null"] else top["text"], g))
    return float(np.mean(f))

alphas = np.logspace(-4, 1, 51)
calib_curve = pd.DataFrame([dict(alpha=a, top1_F1=top1_f1(calib.cands_full, calib.answer, a),
                                 MRR=np.mean([reciprocal_rank(relevance_vector(rank_with_null_bias(c, a), g)) for c, g in zip(calib.cands_full, calib.answer)]))
                            for a in alphas])
# tolerance rule: largest alpha within 0.5 pp of the best train F1
best_f1 = calib_curve.top1_F1.max()
NULL_ALPHA = float(f'{calib_curve[calib_curve.top1_F1 >= best_f1 - 0.005].alpha.max():.3g}')
ALPHA_F1_OPT = float(f'{calib_curve.loc[calib_curve.top1_F1.idxmax(), "alpha"]:.3g}')
print(f"F1-optimal alpha = {ALPHA_F1_OPT} (F1={best_f1:.4f}); chosen alpha (tolerance rule) = {NULL_ALPHA} "
      f"(F1={top1_f1(calib.cands_full, calib.answer, NULL_ALPHA):.4f})")
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.semilogx(calib_curve.alpha, calib_curve.top1_F1, "-o", ms=3, label="top-1 F1 (train dev)")
ax.semilogx(calib_curve.alpha, calib_curve.MRR, "-s", ms=3, label="MRR (train dev)")
ax.axvline(NULL_ALPHA, color="grey", ls="--"); ax.axvline(1, color="red", ls=":", lw=1)
ax.set(xlabel="null-score multiplier α (log scale)", ylabel="score", title=f"Null-bias calibration on train split (chosen α = {NULL_ALPHA})")
ax.legend(); ax.grid(alpha=.3); plt.tight_layout(); plt.savefig(OUT / "null_bias_calibration.png", dpi=150); plt.show()
print(f"N calibration questions = {len(calib)} ({len(calib_adv)} adversarial). Chosen alpha = {NULL_ALPHA}")
print(calib_curve.iloc[::5].round(4).to_string(index=False))

# re-tune alpha without unverified synthetic items, and on natural questions only
calib_adv["verified_unanswerable"], _ = audit(calib_adv)
def tune(df):
    f = np.array([top1_f1(df.cands_full, df.answer, a) for a in alphas])
    return float(f"{alphas[f >= f.max() - 0.005].max():.3g}")
calib_verified = pd.concat([calib_nat, calib_adv[calib_adv.verified_unanswerable]], ignore_index=True)
print(f"Train adversarial items verified unanswerable by the audit: {calib_adv.verified_unanswerable.sum()} of {len(calib_adv)}.")
print(f"alpha re-tuned on natural + verified adversarial items: {tune(calib_verified)} | on natural train questions only: {tune(calib_nat)} "
      f"| chosen: {NULL_ALPHA}")

# %% [markdown]
# ## 5. Running Pipeline A on the full validation set (+ adversarial unanswerable set)

# %%
t0 = time.time()
val_df["query"], val_df["cands_full"] = run_pipeline_a(val_df, HISTORY_TURNS)
adv_df["query"], adv_df["cands_full"] = run_pipeline_a(adv_df, 0)
print(f"Inference on {len(val_df) + len(adv_df)} questions: {time.time() - t0:.1f}s on {DEVICE}")

all_df = pd.concat([val_df.assign(split="natural"), adv_df.assign(split="adversarial")], ignore_index=True)
all_df["candidates_raw"] = all_df.cands_full.map(lambda c: rank_with_null_bias(c, 1.0))      # uncalibrated model
all_df["candidates"] = all_df.cands_full.map(lambda c: rank_with_null_bias(c, NULL_ALPHA))   # final system
all_df["rels"] = [relevance_vector(c, g) for c, g in zip(all_df.candidates, all_df.answer)]
all_df["top1"] = all_df.candidates.map(lambda c: c[0]["text"])
all_df["top1_conf"] = all_df.candidates.map(lambda c: c[0]["confidence"])
all_df["no_answer_flag"] = all_df.candidates.map(lambda c: c[0]["is_null"])
all_df["rr"] = all_df.rels.map(reciprocal_rank)
all_df["ap"] = all_df.rels.map(average_precision)
all_df["first_rel_rank"] = all_df.rels.map(lambda r: (r.index(1) + 1) if 1 in r else np.nan)

# persist the system outputs (Top-K ranked lists with confidences)
with open(OUT / "pipelineA_topk_candidates.jsonl", "w", encoding="utf-8") as f:
    for _, r in all_df.iterrows():
        f.write(json.dumps(dict(split=r.split, source=r.source, story_id=int(r.story_id), turn=int(r.turn),
                                query=r.query, gold=r.answer,
                                topk=[dict(rank=i + 1, text=c["text"], confidence=round(c["confidence"], 6),
                                           no_answer_flag=c["is_null"], relevant=bool(rv))
                                      for i, (c, rv) in enumerate(zip(r.candidates, r.rels))]), ensure_ascii=False) + "\n")
print("saved", OUT / "pipelineA_topk_candidates.jsonl")

# %% [markdown]
# ### 5.1 System output: Top-K ranked candidate lists with confidence scores
# ✔ marks a candidate judged relevant to the gold answer. The `<NO ANSWER>` confidence is shown after the calibration factor α is applied.
# All 8,283 ranked lists are saved in `outputs/partA/pipelineA_topk_candidates.jsonl`.

# %%
def show_topk(row, k=TOP_K):
    print("=" * 110)
    print(f"[{row.split}/{row.source}] story {row.story_id}, turn {row.turn}")
    print("Context  :", row.story[:300].replace("\n", " "), "...")
    print("Query    :", row.query)
    print("Gold     :", row.answer)
    for i, (c, rv) in enumerate(zip(row.candidates[:k], row.rels[:k]), start=1):
        flag = "  <-- NO-ANSWER FLAG" if c["is_null"] else ""
        print(f"  #{i:<2} conf={c['confidence']:.4f}  {'✔' if rv else ' '}  {' '.join(c['text'].split())[:70]}{flag}")

demo = pd.concat([
    all_df[(all_df.split == "natural") & (all_df.atype == "span")].sample(3, random_state=1),
    all_df[(all_df.split == "natural") & (all_df.atype == "unknown")].sample(2, random_state=1),
    all_df[all_df.split == "adversarial"].sample(2, random_state=1)])
for _, row in demo.iterrows():
    show_topk(row)

# %% [markdown]
# ## 6. Evaluation results: Recall@K, MRR, MAP
# Rank metrics are computed on questions whose gold answer is an extractable **span** or **unknown**. The 1,613 *yes/no* questions are
# reported separately: a span extractor cannot output the tokens "yes"/"no" unless they happen to occur in the passage, so including them would measure
# a task the architecture cannot do rather than ranking quality. §6.3 brings them back at evidence level and also scores them as plain failures.
#
# **MAP and near-duplicates.** Candidates are de-duplicated only by exact normalised text, so "*the yard*", "*in the yard*" and "*play in the yard*" can
# all be relevant, and AP averages precision over every one of them. The extra column **MAP (no near-duplicates)** counts a relevant candidate only if its
# passage span does not overlap an earlier relevant candidate, so each distinct answer is counted once. This shows how much the variants move MAP, and in
# which direction.

# %%
def suppress_overlaps(cands, rels):
    """Relevance with near-duplicates removed: a relevant span overlapping an earlier relevant span is not counted again."""
    kept, out = [], []
    for c, r in zip(cands, rels):
        dup = bool(r) and not c["is_null"] and any(c["char_start"] < e and s < c["char_end"] for s, e in kept)
        out.append(0 if dup else r)
        if r and not c["is_null"]:
            kept.append((c["char_start"], c["char_end"]))
    return out

rank_df = all_df[all_df.atype != "yes/no"].copy()
rank_df["rels_nodup"] = [suppress_overlaps(c, r) for c, r in zip(rank_df.candidates, rank_df.rels)]
groups = {
    "ALL (natural span + unknown + adversarial)": rank_df,
    "natural – span answers": rank_df[(rank_df.split == "natural") & (rank_df.atype == "span")],
    "natural – unknown (unanswerable)": rank_df[(rank_df.split == "natural") & (rank_df.atype == "unknown")],
    "adversarial – unanswerable": rank_df[rank_df.split == "adversarial"],
}
extra_groups = {
    "natural only (span + unknown)": rank_df[rank_df.split == "natural"],
    "adversarial – verified by the label audit": rank_df[(rank_df.split == "adversarial") & (rank_df.verified_unanswerable == True)],
}
summary = pd.DataFrame({name: dict(**mean_metrics(g.rels.tolist()), **{"MAP (no near-duplicates)": np.mean([average_precision(r) for r in g.rels_nodup])})
                        for name, g in {**groups, **extra_groups}.items()}).T
summary["N"] = summary["N"].astype(int)
display(summary.round(4))
nat_rank = rank_df[rank_df.split == "natural"]
raw_rels_all = [relevance_vector(c, g) for c, g in zip(rank_df.candidates_raw, rank_df.answer)]
raw_vs_cal = pd.DataFrame({
    "all ranked – uncalibrated (α=1)": mean_metrics(raw_rels_all),
    f"all ranked – calibrated (α={NULL_ALPHA})": mean_metrics(rank_df.rels.tolist()),
    "natural only – uncalibrated (α=1)": mean_metrics([r for r, s in zip(raw_rels_all, rank_df.split) if s == "natural"]),
    f"natural only – calibrated (α={NULL_ALPHA})": mean_metrics(nat_rank.rels.tolist())}).T
raw_vs_cal["N"] = raw_vs_cal["N"].astype(int)
print("Effect of the null-score calibration, with and without the synthetic questions:")
display(raw_vs_cal.round(4))
summary.round(4).to_csv(OUT / "rank_metrics_summary.csv")

by_domain = pd.DataFrame({src: mean_metrics(g.rels.tolist())
                          for src, g in rank_df[rank_df.split == "natural"].groupby("source")}).T
print("Per-domain (natural questions):")
display(by_domain.round(4))

# %% [markdown]
# ### 6.1 Classic QA scores and the unanswerable flag
# The top-1 candidate is the system answer. `<NO ANSWER>` is mapped to `unknown`.

# %%
def sys_answer(row):
    return "unknown" if row.no_answer_flag else row.top1
all_df["pred"] = all_df.apply(sys_answer, axis=1)
all_df["em"] = [float(normalize_answer(p) == normalize_answer(g)) for p, g in zip(all_df.pred, all_df.answer)]
all_df["f1"] = [token_f1(p, g) for p, g in zip(all_df.pred, all_df.answer)]
qa = all_df.groupby(["split", "atype"])[["em", "f1"]].mean().round(4)
qa["N"] = all_df.groupby(["split", "atype"]).size()
display(qa)

y_true = (all_df.atype == "unknown").values
y_pred = all_df.no_answer_flag.values
def flag_prf(mask):
    t, p = y_true[mask], y_pred[mask]
    tp, fp, fn = (t & p).sum(), (~t & p).sum(), (t & ~p).sum()
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(N=int(mask.sum()), unanswerable=int(t.sum()), TP=int(tp), FP=int(fp), FN=int(fn),
                precision=pr, recall=rc, F1=2 * pr * rc / max(pr + rc, 1e-9), abstention_on_answerable=p[~t].mean())
is_nat = (all_df.split == "natural").values
unanimous = is_nat & y_true & all_df.refs.map(lambda r: all(answer_type(x) == "unknown" for x in r)).values
verified = (all_df.verified_unanswerable == True).values
flag_tbl = pd.DataFrame({
    "all (natural + 300 synthetic)": flag_prf(np.ones(len(all_df), bool)),
    "natural CoQA only (headline)": flag_prf(is_nat),
    "natural answerable + unanimous unknowns": flag_prf(is_nat & (~y_true | unanimous)),
    "natural answerable + verified synthetic": flag_prf((is_nat & ~y_true) | verified)}).T
print("No-answer flag. Precision depends on how many unanswerable questions a set contains, so the abstention rate on answerable")
print("questions and the recall on unanswerable ones are the measures to compare across sets.")
display(flag_tbl.round(3))
for name, m in [("natural unknown", is_nat & y_true), ("unanimous unknown", unanimous), ("adversarial", all_df.split == "adversarial"),
                ("verified adversarial", verified), ("answerable span", all_df.atype == "span"), ("yes/no", all_df.atype == "yes/no")]:
    print(f"  flag rate on {name:<20}: {all_df[m].no_answer_flag.mean():.3f}  (N={int(np.sum(m))})")

# diagnostic only: flag precision/recall as alpha varies
diag = []
for a in np.logspace(-4, 1, 26):
    flag = np.array([rank_with_null_bias(c, a, 1)[0]["is_null"] for c in all_df.cands_full])
    tp_, fp_, fn_ = (y_true & flag).sum(), (~y_true & flag).sum(), (y_true & ~flag).sum()
    p_, r_ = tp_ / max(tp_ + fp_, 1), tp_ / max(tp_ + fn_, 1)
    diag.append(dict(alpha=a, precision=p_, recall=r_, F1=2 * p_ * r_ / max(p_ + r_, 1e-9),
                     answerable_abstention_rate=flag[~y_true].mean()))
diag = pd.DataFrame(diag)
fig, ax = plt.subplots(figsize=(7, 3.8))
for c in ["precision", "recall", "F1", "answerable_abstention_rate"]:
    ax.semilogx(diag.alpha, diag[c], "-o", ms=3, label=c)
ax.axvline(NULL_ALPHA, color="grey", ls="--", label=f"chosen α={NULL_ALPHA}"); ax.axvline(1, color="red", ls=":", lw=1, label="raw model α=1")
ax.set(xlabel="α (null-score multiplier)", title="No-answer flag trade-off on validation (diagnostic)"); ax.legend(fontsize=7); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "no_answer_flag_tradeoff.png", dpi=150); plt.show()

# %% [markdown]
# ### 6.2 Multi-reference evaluation against four human answers
# A candidate is now relevant if it matches **any** of the four human answers (token-F1 ≥ 0.5). The no-answer candidate is relevant if any annotator said
# `unknown`. The official CoQA **leave-one-out F1** is also reported for the top-1 answer: for each of the four references, take the best F1
# against the *other three*, then average. The same protocol applied to each human answer against the others gives the **human agreement ceiling**.

# %%
def relevance_vector_multi(cands, refs, threshold=F1_REL_THRESHOLD):
    rel = np.zeros(len(cands), dtype=int)
    for g in refs:
        rel |= np.array(relevance_vector(cands, g, threshold), dtype=int)
    return rel.tolist()

def coqa_loo_f1(pred, refs):
    """Official CoQA protocol: average over references of the best F1 against the remaining references."""
    if len(refs) == 1:
        return token_f1(pred, refs[0])
    return float(np.mean([max(token_f1(pred, refs[j]) for j in range(len(refs)) if j != i) for i in range(len(refs))]))

rank_df["rels_multi"] = [relevance_vector_multi(c, r) for c, r in zip(rank_df.candidates, rank_df.refs)]
multi = pd.DataFrame({"single gold answer (HF copy)": mean_metrics(rank_df.rels.tolist()),
                      "any of 4 human answers (official)": mean_metrics(rank_df.rels_multi.tolist())}).T
multi["N"] = multi["N"].astype(int)
display(multi.round(4))

span_nat = all_df[(all_df.split == "natural") & (all_df.atype == "span")]
sys_loo = np.mean([coqa_loo_f1(p, r) for p, r in zip(span_nat.pred, span_nat.refs)])
hum_loo = np.mean([np.mean([max(token_f1(r[i], r[j]) for j in range(4) if j != i) for i in range(4)]) for r in span_nat.refs])
print(f"Span questions (N={len(span_nat)}): Pipeline A top-1 F1 = {span_nat.f1.mean():.3f} (single reference) | "
      f"{sys_loo:.3f} (official 4-reference protocol) | human agreement ceiling = {hum_loo:.3f}")

# %% [markdown]
# ### 6.3 Yes/no questions: evidence-level ranking
# A span extractor cannot output "yes"/"no", so §6 left the 1,619 yes/no questions out of the rank metrics. CoQA also marks the **rationale**, the
# passage evidence each human answer was based on. We can therefore still ask whether Pipeline A *finds the evidence* for a yes/no question: a candidate is
# **evidence-relevant** if at least half of its characters fall inside the gold rationale. The same criterion applied to span questions shows that it
# is comparable to the answer-level one. The fourth row combines answer-level relevance (span/unknown) and evidence-level relevance (yes/no), so **every
# validation question** is covered. The last row is the strict answer-level view of the same 7,983 questions: a yes/no question counts as a miss
# unless "yes"/"no" itself is in the list, which shows the full cost of the architecture's yes/no limit.

# %%
def evidence_relevance(cands, r_start, r_end):
    out = []
    for c in cands:
        if c["is_null"] or r_start < 0:
            out.append(0); continue
        overlap = max(0, min(c["char_end"], r_end) - max(c["char_start"], r_start))
        out.append(int(overlap / max(c["char_end"] - c["char_start"], 1) >= 0.5))
    return out

nat_all = all_df[all_df.split == "natural"].copy()
nat_all["rels_ev"] = [evidence_relevance(c, s_, e_) for c, s_, e_ in zip(nat_all.candidates, nat_all.rationale_start, nat_all.rationale_end)]
nat_all["rels_combined"] = [ev if t == "yes/no" else r for t, ev, r in zip(nat_all.atype, nat_all.rels_ev, nat_all.rels)]
ev_tbl = pd.DataFrame({
    "yes/no – evidence-level": mean_metrics(nat_all[nat_all.atype == "yes/no"].rels_ev.tolist()),
    "span – evidence-level (for comparison)": mean_metrics(nat_all[nat_all.atype == "span"].rels_ev.tolist()),
    "span – answer-level (§6)": mean_metrics(nat_all[nat_all.atype == "span"].rels.tolist()),
    "ALL 7,983 natural questions (answer-level; evidence-level for yes/no)": mean_metrics(nat_all.rels_combined.tolist()),
    "ALL 7,983 natural questions (answer-level; yes/no counted as misses)": mean_metrics(nat_all.rels.tolist())}).T
ev_tbl["N"] = ev_tbl["N"].astype(int)
display(ev_tbl.round(4))
print(f"Top-1 answer over all {len(nat_all)} natural questions (yes/no included, so they count as failures): "
      f"EM = {nat_all.em.mean():.3f}, F1 = {nat_all.f1.mean():.3f}")

# %% [markdown]
# ### 6.4 Statistical uncertainty: story-clustered bootstrap 95 % confidence intervals
# Questions in the same story are not independent: they share a passage and a conversation. We therefore resample **whole stories** with
# replacement (2,000 resamples) and report the 2.5–97.5 percentile interval. Each adversarial question is its own cluster. The calibration gain is
# tested with a **paired** bootstrap on the per-question difference between the calibrated and uncalibrated rankings.

# %%
def cluster_bootstrap(values, clusters, weights=None, B=2000, seed=SEED):
    """Percentile CI of weighted means of each column of `values`, resampling whole clusters."""
    values = np.asarray(values, float); values = values[:, None] if values.ndim == 1 else values
    weights = np.ones_like(values) if weights is None else np.asarray(weights, float).reshape(values.shape)
    _, inv = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    k = inv.max() + 1
    S = np.zeros((k, values.shape[1])); W = np.zeros_like(S)
    np.add.at(S, inv, values * weights); np.add.at(W, inv, weights)
    draws = np.random.default_rng(seed).integers(0, k, (B, k))
    est = S[draws].sum(1) / W[draws].sum(1)
    return np.percentile(est, 2.5, axis=0), np.percentile(est, 97.5, axis=0)

rank_df["cluster"] = np.where(rank_df.split == "natural", "s" + rank_df.story_id.astype(str), "adv" + rank_df.index.astype(str))
per_q = np.column_stack([[recall_at_k(r, k) for r in rank_df.rels] for k in (1, 3, 5, 10)] +
                        [rank_df.rels.map(reciprocal_rank).values, rank_df.rels.map(average_precision).values])
lo, hi = cluster_bootstrap(per_q, rank_df.cluster)
ci = pd.DataFrame({"estimate": per_q.mean(0), "95% CI low": lo, "95% CI high": hi},
                  index=["Recall@1", "Recall@3", "Recall@5", "Recall@10", "MRR", "MAP"])
ci["± (half-width)"] = (ci["95% CI high"] - ci["95% CI low"]) / 2
display(ci.round(4))

raw_rels = [relevance_vector(c, g) for c, g in zip(rank_df.candidates_raw, rank_df.answer)]
diff = np.column_stack([[recall_at_k(a, 1) - recall_at_k(b, 1) for a, b in zip(rank_df.rels, raw_rels)],
                        [reciprocal_rank(a) - reciprocal_rank(b) for a, b in zip(rank_df.rels, raw_rels)]])
dlo, dhi = cluster_bootstrap(diff, rank_df.cluster)
for name, d, l, h in zip(["Recall@1", "MRR"], diff.mean(0), dlo, dhi):
    print(f"Calibration gain in {name}, all ranked questions: {d:+.4f}  (95% CI {l:+.4f} to {h:+.4f})")
nat_m = (rank_df.split == "natural").values
dlo_n, dhi_n = cluster_bootstrap(diff[nat_m], rank_df.cluster[nat_m])
for name, d, l, h in zip(["Recall@1", "MRR"], diff[nat_m].mean(0), dlo_n, dhi_n):
    print(f"Calibration gain in {name}, natural questions only: {d:+.4f}  (95% CI {l:+.4f} to {h:+.4f})")
lo_n, hi_n = cluster_bootstrap(per_q[nat_m], rank_df.cluster[nat_m])
ci_nat = pd.DataFrame({"estimate": per_q[nat_m].mean(0), "95% CI low": lo_n, "95% CI high": hi_n}, index=ci.index)
ci_nat["± (half-width)"] = (ci_nat["95% CI high"] - ci_nat["95% CI low"]) / 2
print("Natural questions only (no synthetic items):")
display(ci_nat.round(4))
pd.concat({"all ranked": ci, "natural only": ci_nat}).round(4).to_csv(OUT / "rank_metrics_bootstrap_ci.csv")

# %% [markdown]
# ## 7. Visualisation: Recall@K for K = 1…10

# %%
Ks = list(range(1, 11))
def recall_curve(df):
    return [np.mean([recall_at_k(r, k) for r in df.rels]) for k in Ks]

curves = {name: recall_curve(g) for name, g in groups.items()}
main = np.array(curves["ALL (natural span + unknown + adversarial)"])
gains = np.diff(np.concatenate([[0], main]))

# knee point: Kneedle = point of maximum distance from the chord joining (1,R@1) and (10,R@10)
x = (np.array(Ks) - 1) / 9; y = (main - main[0]) / (main[-1] - main[0])
knee_K = Ks[int(np.argmax(y - x))]
pp1_K = next((k for k, g in zip(Ks[1:], gains[1:]) if g < 0.01), None)   # first K whose marginal gain < 1 pp

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ax = axes[0]
styles = ["-o", "--s", ":^", "-.d"]
for (name, cv), st in zip(curves.items(), styles):
    ax.plot(Ks, cv, st, label=name, lw=2 if name.startswith("ALL") else 1.3)
for k, v in zip(Ks, main):
    ax.annotate(f"{v:.3f}", (k, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
ax.axvline(knee_K, color="grey", ls="--", lw=1)
ax.text(knee_K + 0.1, 0.05, f"knee (Kneedle) K={knee_K}", color="grey")
ax.set(xlabel="K (size of candidate list)", ylabel="Recall@K", title="Pipeline A – Recall@K vs K (CoQA validation)",
       xticks=Ks, ylim=(0, 1.05))
ax.grid(alpha=.3); ax.legend(fontsize=8, loc="lower right")

ax = axes[1]
ax.bar(Ks, gains * 100, color=["tab:blue" if g >= 0.01 else "tab:red" for g in gains])
for k, g in zip(Ks, gains):
    ax.text(k, g * 100 + 0.3, f"{g*100:.1f}", ha="center", fontsize=8)
ax.axhline(1, color="red", ls=":", lw=1); ax.text(10.4, 1.2, "1 pp", color="red", fontsize=8)
ax.set(xlabel="K", ylabel="Marginal gain  ΔRecall@K (percentage points)", title="Marginal utility of growing the candidate pool", xticks=Ks)
ax.grid(alpha=.3, axis="y")
plt.tight_layout(); plt.savefig(OUT / "recall_at_k.png", dpi=150); plt.show()

curve_tbl = pd.DataFrame({"K": Ks, "Recall@K": main, "ΔRecall (pp)": gains * 100,
                          "% of Recall@10 reached": main / main[-1] * 100}).round(3)
display(curve_tbl.set_index("K").T)
print(f"Kneedle knee: K={knee_K} | first K with marginal gain < 1pp: K={pp1_K}")

# %% [markdown]
# ### 7.1 Sensitivity of Recall@K to the relevance threshold (a known bias of rank metrics on free-form answers)

# %%
fig, ax = plt.subplots(figsize=(7, 4.5))
sens = {}
for thr in [0.3, 0.5, 0.8, 1.0]:
    rels_t = [relevance_vector(c, g, thr) for c, g in zip(rank_df.candidates, rank_df.answer)]
    sens[thr] = mean_metrics(rels_t)
    ax.plot(Ks, [np.mean([recall_at_k(r, k) for r in rels_t]) for k in Ks], "-o", label=f"F1 ≥ {thr}" + (" (exact match)" if thr == 1 else ""))
ax.set(xlabel="K", ylabel="Recall@K", title="Recall@K under different relevance thresholds", xticks=Ks, ylim=(0, 1))
ax.grid(alpha=.3); ax.legend(); plt.tight_layout(); plt.savefig(OUT / "recall_at_k_threshold_sensitivity.png", dpi=150); plt.show()
display(pd.DataFrame(sens).T.round(4))

# %% [markdown]
# ### 7.2 Is the plateau caused by a lack of diversity? (overlap-suppressed Top-K)
# Critical Analysis 1 (§9.2) argues that lower ranks are mostly nested variants of spans already listed. This is tested directly: the same candidates
# are re-ranked, but a span that overlaps a higher-ranked span in the passage is skipped, so each slot shows a **different part of the passage**.
# Rank 1 is unchanged, so only K ≥ 2 can move.

# %%
def diversify(cands, alpha=NULL_ALPHA, k=TOP_K):
    out, spans = [], []
    for c in rank_with_null_bias(cands, alpha, k=len(cands)):
        if not c["is_null"] and any(c["char_start"] < e and s < c["char_end"] for s, e in spans):
            continue
        out.append(c)
        if not c["is_null"]:
            spans.append((c["char_start"], c["char_end"]))
        if len(out) == k:
            break
    return out

rels_div = [relevance_vector(diversify(c), g) for c, g in zip(rank_df.cands_full, rank_df.answer)]
curve_div = [np.mean([recall_at_k(r, k) for r in rels_div]) for k in Ks]
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(Ks, main, "-o", label="standard Top-K (§7)"); ax.plot(Ks, curve_div, "-s", label="overlap-suppressed Top-K")
ax.set(xlabel="K", ylabel="Recall@K", title="Recall@K with and without near-duplicate spans", xticks=Ks, ylim=(0.5, 1)); ax.grid(alpha=.3); ax.legend()
plt.tight_layout(); plt.savefig(OUT / "recall_at_k_diversified.png", dpi=150); plt.show()
div_tbl = pd.DataFrame({"standard": mean_metrics(rank_df.rels.tolist()), "overlap-suppressed": mean_metrics(rels_div)}).T
display(div_tbl.round(4))
print("Recall@K, overlap-suppressed: " + ", ".join(f"K={k}: {v:.3f}" for k, v in zip(Ks, curve_div)))

# %% [markdown]
# ## 8. Critical Analysis 2: low Recall@1 but high MRR, and confidence calibration
#
# A question has **Recall@1 = 0 but reciprocal rank ≥ 0.5** exactly when the first relevant candidate is at **rank 2**. The model knew the
# answer but ranked a competitor above it. We isolate these *near-miss* cases, sort them into error types, and compare their confidence
# profile with correctly ranked questions.

# %%
ans = rank_df.copy()
ans["p1"] = ans.candidates.map(lambda c: c[0]["confidence"])
ans["p2"] = ans.candidates.map(lambda c: c[1]["confidence"] if len(c) > 1 else 0.0)
ans["margin"] = ans.p1 - ans.p2
ans["mass_topk"] = ans.candidates.map(lambda c: sum(x["confidence"] for x in c))
ans["p_correct"] = [c[int(k) - 1]["confidence"] if not np.isnan(k) else np.nan for c, k in zip(ans.candidates, ans.first_rel_rank)]

def bucket(k):
    if np.isnan(k): return "miss (not in top-10)"
    if k == 1: return "rank 1 (R@1=1)"
    if k == 2: return "rank 2 (R@1=0, RR=0.5)"
    return "rank 3-10 (R@1=0, RR<0.5)"
ans["bucket"] = ans.first_rel_rank.map(bucket)
# 1 if a span gold answer is not verbatim in the passage
ans["abstractive"] = np.where(ans.atype == "span", (~ans.verbatim.astype(bool)).astype(float), np.nan)

prof = ans.groupby("bucket").agg(N=("rr", "size"), share=("rr", lambda s: len(s) / len(ans)), mean_top1_conf=("p1", "mean"),
                                 median_top1_conf=("p1", "median"), mean_margin=("margin", "mean"),
                                 mean_conf_of_correct=("p_correct", "mean"), mean_topk_mass=("mass_topk", "mean"),
                                 share_abstractive_gold=("abstractive", "mean")).round(4)
display(prof)

near = ans[ans.first_rel_rank == 2].copy()
def error_type(r):
    top = r.candidates[0]
    if r.atype == "unknown":
        return "false answer (span ranked above NO-ANSWER)"
    if top["is_null"]:
        return "false abstention (NO-ANSWER ranked above gold)"
    f = token_f1(top["text"], r.answer)
    if f > 0:
        return "boundary error (top-1 overlaps gold, F1<0.5)"
    return "distractor (top-1 unrelated span)"
near["error_type"] = near.apply(error_type, axis=1)
et = near.error_type.value_counts().to_frame("count")
et["share"] = (et["count"] / len(near)).round(3)
et["mean_top1_conf"] = near.groupby("error_type").p1.mean().round(3)
et["mean_conf_of_correct(rank2)"] = near.groupby("error_type").p_correct.mean().round(3)
display(et)

# near-misses of the uncalibrated model
raw_near = ans[[1 in r[:2] and r[0] == 0 for r in (relevance_vector(c, g) for c, g in zip(ans.candidates_raw, ans.answer))]]
raw_null_top = raw_near.candidates_raw.map(lambda c: c[0]["is_null"]).mean()
print(f"Uncalibrated model: {len(raw_near)} rank-2 near-misses ({len(raw_near)/len(ans):.1%}), "
      f"{raw_null_top:.1%} of them with <NO ANSWER> wrongly on top.")
print(f"Calibrated model  : {len(near)} rank-2 near-misses ({len(near)/len(ans):.1%}).")

cols = ["source", "query", "answer", "top1", "p1", "p_correct", "margin", "error_type"]
near["correct_cand"] = [c[1]["text"] for c in near.candidates]
cases = near.sort_values("margin")[["source", "question", "answer", "top1", "p1", "correct_cand", "p_correct", "margin", "error_type"]]
cases.to_csv(OUT / "low_recall1_high_mrr_cases.csv", index=False)
print(f"{len(near)} near-miss questions ({len(near)/len(ans):.1%} of ranked set). Sample (smallest confidence margins first):")
display(cases.head(12).round(3))

# %% [markdown]
# ### 8.1 Group-level view: where is Recall@1 low relative to MRR?
# Groups of questions (by domain and by question word) with a large **MRR − Recall@1** gap contain many rank-2 answers. The model has the
# right evidence but mis-orders it.

# %%
def qword(q):
    w = q.lower().split()
    for cand in ["what", "who", "where", "when", "why", "how many", "how", "which", "whose"]:
        if " ".join(w[:len(cand.split())]) == cand or cand in w[:3]:
            return cand
    return "other"
nat = ans[ans.split == "natural"].copy(); nat["qword"] = nat.question.map(qword)
grp = []
for col in ["source", "qword"]:
    for v, g in nat.groupby(col):
        if len(g) >= 40:
            grp.append(dict(group=f"{col}={v}", N=len(g), R1=np.mean([recall_at_k(r, 1) for r in g.rels]),
                            MRR=g.rr.mean(), MAP=g.ap.mean(), mean_top1_conf=g.p1.mean()))
grp = pd.DataFrame(grp); grp["MRR−R@1 gap"] = grp.MRR - grp.R1; grp["MRR/R@1"] = grp.MRR / grp.R1
display(grp.sort_values("MRR−R@1 gap", ascending=False).round(3))

# %% [markdown]
# ### 8.2 Calibration of the top-1 confidence (reliability diagram and ECE)
# $\text{ECE}=\sum_b \frac{\lvert B_b\rvert}{N}\,\lvert \text{acc}(B_b)-\text{conf}(B_b)\rvert$ over 10 equal-width confidence bins. Accuracy means the top-1 candidate is relevant.

# %%
def ece(conf, correct, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1); e = 0.0; rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
            rows.append((lo, hi, m.sum(), conf[m].mean(), correct[m].mean()))
    return e, pd.DataFrame(rows, columns=["lo", "hi", "n", "conf", "acc"])

conf = ans.p1.values; correct = np.array([r[0] for r in ans.rels], dtype=float)
ece_raw, rel_tbl = ece(conf, correct)
# confidence re-normalised over the Top-K list (what a user of the ranked list sees)
conf_norm = (ans.p1 / ans.mass_topk).values
ece_norm, rel_tbl_n = ece(conf_norm, correct)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, tbl, e, title in [(axes[0], rel_tbl, ece_raw, "raw p_start·p_end"), (axes[1], rel_tbl_n, ece_norm, "renormalised over Top-10")]:
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    ax.bar((tbl.lo + tbl.hi) / 2, tbl.acc, width=0.09, alpha=.6, label="accuracy (R@1)")
    ax.plot(tbl.conf, tbl.acc, "o-", color="tab:red", label="(mean conf, acc)")
    for _, r in tbl.iterrows():
        ax.text((r.lo + r.hi) / 2, 0.02, int(r.n), ha="center", fontsize=7, rotation=90)
    ax.set(title=f"Reliability – {title}\nECE = {e:.3f}", xlabel="top-1 confidence", ylabel="empirical accuracy", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "calibration_reliability.png", dpi=150); plt.show()

buckets = ["rank 1 (R@1=1)", "rank 2 (R@1=0, RR=0.5)", "rank 3-10 (R@1=0, RR<0.5)", "miss (not in top-10)"]
labels = ["rank 1\n(R@1=1)", "rank 2\n(near-miss)", "rank 3-10", "miss"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, col, title in [(axes[0], "p1", "Top-1 confidence"), (axes[1], "margin", "Confidence margin p₁ − p₂")]:
    data = [ans[ans.bucket == b][col].values for b in buckets]
    bp = ax.boxplot(data, tick_labels=labels, showfliers=False, patch_artist=True, medianprops=dict(color="black"))
    for patch, colr in zip(bp["boxes"], ["tab:green", "tab:orange", "tab:purple", "tab:red"]):
        patch.set_facecolor(colr); patch.set_alpha(.45)
    for i, d in enumerate(data, 1):
        ax.text(i, np.median(d), f" {np.median(d):.3f}", va="bottom", fontsize=8)
    ax.set(title=f"{title} by position of the first relevant answer", ylabel=col); ax.grid(alpha=.3, axis="y")
plt.tight_layout(); plt.savefig(OUT / "confidence_by_bucket.png", dpi=150); plt.show()
print(f"ECE raw = {ece_raw:.4f} | ECE (Top-10-renormalised) = {ece_norm:.4f}")
print(f"Overall accuracy@1 = {correct.mean():.4f}, mean top-1 confidence = {conf.mean():.4f}")

# %% [markdown]
# ### 8.3 Custom test cases (hand-written passage, not from CoQA)
# The same pipeline (H = 0, α = calibrated) on an original passage. The questions include a follow-up, a yes/no question and two unanswerable questions.

# %%
CUSTOM_PASSAGE = ("The Riverside Public Library opened in 1932 in a small brick building on Mill Street. It was founded by "
    "Margaret Okafor, a retired schoolteacher who donated 600 books from her own collection. In 1975 the library moved to a "
    "larger building next to the town hall, and today it holds more than 80,000 books. The library is open from Monday to "
    "Saturday, and every Thursday evening it hosts a free chess club for teenagers.")
CUSTOM_QS = ["When did the Riverside Public Library open?", "Who founded it?", "How many books did she donate?",
             "Where did the library move in 1975?", "Is the library open on Sundays?",
             "How much does the chess club cost?", "What is the name of the head librarian today?",
             "Who won the chess tournament in 2019?"]
_, cust = run_pipeline_a(pd.DataFrame(dict(question=CUSTOM_QS, history=[[]] * len(CUSTOM_QS), story=[CUSTOM_PASSAGE] * len(CUSTOM_QS))), 0)
print("PASSAGE:", CUSTOM_PASSAGE)
print()
for q, c in zip(CUSTOM_QS, cust):
    top = rank_with_null_bias(c, NULL_ALPHA, 5)
    print(f"Q: {q}")
    print(f"   SYSTEM ANSWER: {'<NO ANSWER> (flagged unanswerable)' if top[0]['is_null'] else top[0]['text']}")
    for i, x in enumerate(top, 1):
        print(f"     #{i} conf={x['confidence']:.4f}  {x['text']}")

# %% [markdown]
# ## 9. Written analysis
#
# ### 9.1 Results at a glance
# | Set (N) | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | MAP |
# |---|---|---|---|---|---|---|
# | **All ranked questions (6,664)** | **0.560** | **0.685** | **0.723** | **0.769** | **0.631** | **0.541** |
# | natural questions only, span + unknown (6,364) | 0.555 | 0.682 | 0.720 | 0.766 | 0.627 | 0.532 |
# | natural span answers (6,297) | 0.557 | 0.685 | 0.724 | 0.769 | 0.630 | 0.534 |
# | natural *unknown* (67) | 0.313 | 0.403 | 0.418 | 0.478 | 0.365 | 0.365 |
# | adversarial unanswerable (300) | 0.667 | 0.753 | 0.787 | 0.840 | 0.721 | 0.721 |
# | adversarial, verified by the label audit (267) | 0.730 | 0.809 | 0.839 | 0.895 | 0.780 | 0.780 |
# | **all 7,983 natural questions, yes/no counted as misses** | 0.443 | 0.545 | 0.577 | 0.615 | 0.501 | 0.425 |
#
# The 300 synthetic questions are 4.5 % of the ranked set, so the natural-only row is within 0.5 pp of the headline row. The last row is the strict
# answer-level view of every validation question: the 1,619 yes/no questions (20 % of CoQA) count as failures.
#
# * **Pipeline A is a single-turn reader.** On the train split, prepending gold history *hurts* this SQuAD-trained model: MRR falls from 0.583 at H=0 to
#   0.384 at H=3. The model was never trained on dialogue-formatted queries, and the extra Q/A text pulls attention toward spans that answered *earlier*
#   turns. **H = 0** was used, so each question is answered on its own and follow-ups like "*Where did she live?*" get no help from earlier turns. Since no
#   history is used, the scores would be the same with the system's own earlier answers. The conversational side of CoQA is handled in Pipeline B.
# * **Null calibration, and whether it depends on the synthetic questions.** A single scalar on the no-answer score, α = 0.02 tuned on the train split,
#   raised Recall@1 from 0.510 to 0.560 and MRR from 0.607 to 0.631, and cut the abstention rate on answerable questions from 28 % to 10.5 %. The gain
#   is **larger on natural questions alone**: +6.2 pp Recall@1 (95 % CI +5.5 to +6.9) and +3.4 pp MRR (CI +3.0 to +3.7). Re-tuning α without the
#   audit-rejected synthetic items gives 0.013, and on natural train questions alone 0.0013. All three values sit on the flat top of the calibration
#   curve (train top-1 F1 within 0.5 pp of the best), so the choice is not an artefact of the synthetic set.
# * **The synthetic labels were audited (§1.1).** An LLM judge, told to be lenient, found that 33 of the 300 synthetic questions (11 %) *are* answerable
#   in their foreign story ("*where'd they go?*" → "*Virginia*"). On the 267 verified items Recall@1 is 0.730, against 0.667 on all 300: the unverified
#   items were mostly cases where the reader rightly found an answer. On the train side, 106 of 113 items passed.
# * **The no-answer flag on natural data is weak (§6.1).** With the synthetic items, flag precision is 0.210, recall 0.602 and F1 0.312. **On natural CoQA
#   alone, precision is 0.025, recall 0.313 and F1 0.046**: the flag fires on 10.5 % of the 7,916 answerable questions (829 false alarms) and catches
#   21 of 67 unknowns. Precision is low mostly because natural unknowns are rare (0.8 %): even a flag with the same recall and abstention rate would have
#   low precision at that base rate. The base-rate-free measures are the abstention rate on answerable questions (10.5 %) and the recall on unknowns
#   (31 % on all 67; 46 %, 6 of 13, on the unknowns all four annotators agree on). In deployment, the `<NO ANSWER>` flag on its own is not reliable;
#   the ranked list, where `<NO ANSWER>` sits next to the best spans, is the more useful output.
# * **Classic QA scores.** On span questions, top-1 EM is 0.390 and F1 is 0.527. The 1,619 *yes/no* questions score F1 ≈ 0: a span extractor cannot
#   produce "yes"/"no". Over all 7,983 natural questions top-1 F1 is therefore only 0.420. This is a structural limit of Pipeline A that Pipeline B does not have.
# * **Four human references (§6.2).** Scoring against all four CoQA annotators raises every metric by 7–8 pp: Recall@1 goes from 0.560 to 0.639 and
#   MRR from 0.631 to 0.705. Part of the apparent error was a single, strict reference. Under the official 4-reference protocol, top-1 F1 on span
#   questions is 0.608, against a human agreement ceiling of 0.884.
# * **Yes/no questions at evidence level (§6.3).** Pipeline A ranks the gold rationale first for 50.8 % of yes/no questions (MRR 0.587), close to its
#   evidence-level score on span questions (0.588). It finds the evidence; it just cannot say "yes" or "no". Combining answer level (span/unknown) and
#   evidence level (yes/no), Recall@1 over all 7,983 questions is 0.545 and MRR 0.619; counting yes/no as misses instead, 0.443 and 0.501.
# * **The low natural-unknown scores partly reflect the labels.** For 81 % of the 67 questions labelled `unknown`, at least one of the other three
#   annotators *did* give an answer (§1.2), so many of these "unanswerable" questions are contested.
# * **Uncertainty (§6.4).** Story-clustered bootstrap 95 % confidence intervals are about ±1.5 pp: Recall@1 0.545–0.575, MRR 0.618–0.644, MAP 0.530–0.552
#   (natural only: Recall@1 0.539–0.571, MRR 0.613–0.641). The calibration gain is significant: +5.0 pp Recall@1 (95 % CI +4.4 to +5.7) and +2.5 pp MRR (+2.1 to +2.8).
# * **Metric bias, relevance threshold.** The relevance threshold moves the absolute numbers a lot: Recall@1 is 0.597 at F1 ≥ 0.3 and 0.402 at exact match.
#   The *shape* of the curve barely changes, though: Recall@3/Recall@10 is 0.89 at F1 ≥ 0.5 and 0.85 at EM. Conclusions about K hold, but scores from different
#   papers are comparable only under the same matching rule.
# * **Metric bias, near-duplicate answers.** **MAP < MRR** because the list often holds several overlapping variants of the gold answer ("*the yard*",
#   "*in the yard*", "*play in the yard*") and AP averages precision over all of them. Variants that appear *below* unrelated candidates have low P@k and
#   pull AP down. Counting each distinct answer once raises MAP from 0.541 to **0.621**, close to MRR (0.631). On this data, MAP is therefore *not*
#   inflated by near-duplicates; it is depressed by them, and it mostly measures how scattered the answer variants are. For unanswerable questions there
#   is exactly one relevant candidate (`<NO ANSWER>`), so MAP = MRR, as the table shows.
#
# ### 9.2 Critical Analysis 1: the point of diminishing returns
# Recall@K rises from **0.560 (K=1)** to **0.647 (K=2, +8.7 pp)** and **0.685 (K=3, +3.8 pp)**. After that each extra candidate
# adds 2.3, 1.5, 1.3 pp, and from K = 7 onward **less than 1 pp**: K=10 adds only 0.5 pp. By **K = 3** the list already reaches **89 %** of
# the Recall@10 ceiling, and the Kneedle algorithm also places the knee at **K = 3**.
#
# **Answer: past K ≈ 3 a larger candidate pool stops providing meaningful utility.** K = 4–5 is still defensible when a
# downstream re-ranker or reader is cheap, since it adds about 4 pp for 2 more candidates. Beyond K = 5, each additional candidate buys under 1.5 pp while
# adding noise for the user or the reader. The curve saturates at 0.77, not 1.0, for two reasons:
# 1. **Lack of diversity in the candidate pool.** Lower ranks are often nested or overlapping versions of spans already listed
#    ("*in the yard*" → "*the yard*" → "*to play in the yard*"), so a larger K re-samples the same evidence. §7.2 tests this: skipping spans
#    that overlap a higher-ranked one raises Recall@3 from 0.685 to 0.700 and Recall@5 from 0.723 to 0.741, so the knee is reached slightly
#    earlier (91.7 % of Recall@10 by K = 3). It does **not** lift the ceiling: Recall@10 stays at 0.763–0.769. Diversity explains part of the
#    slow climb, but not the plateau.
# 2. **Unreachable answers, the main cause of the plateau.** 37 % of questions that are still missed at K = 10 have an *abstractive* gold answer that is not a verbatim
#    passage span, against only 7 % of questions answered correctly at rank 1. No value of K can retrieve a string that is not in the passage. Fixing
#    these needs a different architecture, such as Pipeline B, not a larger K.
#
# ### 9.3 Critical Analysis 2: low Recall@1 but high MRR, and what it says about calibration
# For one question, Recall@1 = 0 together with a high reciprocal rank (RR = 0.5) means the gold answer sits at **rank 2**. We isolated **580 such
# near-misses (8.7 % of the ranked set)**; they are saved to `outputs/partA/low_recall1_high_mrr_cases.csv`. Across the whole set, MRR (0.631) exceeds Recall@1 (0.560) by 7.1 pp.
# The gap is largest for *how* questions (0.530 → 0.611), elliptical *other* questions such as "*and?*" or "*Where?*" (0.301 → 0.382) and the
# **Gutenberg** domain (0.496 → 0.575), whose old-fashioned prose spreads probability over many candidate spans.
#
# **What the discrepancy shows about confidence calibration:**
# 1. **It is a decision error, not a knowledge error.** In near-miss cases the model's top-1 confidence is low (mean 0.17, median 0.07, versus
#    0.43 and 0.41 when rank 1 is correct). The rank-1/rank-2 margin is tiny (0.09 versus 0.35). The model *ranks* well but cannot *separate*
#    the two leaders, so its scores have poor **resolution** near the top even though they are ordered sensibly. MRR rewards this partial
#    knowledge and Recall@1 ignores it. A large MRR − R@1 gap is therefore a signature of a flat score distribution at the top of the list.
# 2. **The two heads are on different scales.** Before calibration, **67 %** of the 884 near-misses had `<NO ANSWER>` wrongly at rank 1, with the gold span right
#    behind it. One scalar α removed most of them: near-misses fell to 580, Recall@1 rose 5 pp, and Recall@10 barely moved (0.776 → 0.769).
#    The evidence was already in the list. The null head's probability was simply **over-confident** relative to the span head on
#    out-of-domain conversational questions. Low R@1 with high MRR is the diagnostic that exposed this mis-calibration.
# 3. **Span probabilities are fragmented.** The remaining near-misses are **distractors (34 %)**, **boundary errors (30 %)**, where top-1 overlaps the
#    gold but with the wrong length, as in "*laughed*" versus "*Franz laughed*", **false abstentions (32 %)** and false answers (4 %). Boundary errors reveal
#    a structural flaw in $p_{start}\cdot p_{end}$: nested spans share the same start or end mass, so probability is **split across near-duplicates**
#    and the one with the "right" boundary often loses by less than 0.01.
# 4. **Reliability diagram.** The raw top-1 confidence is **under-confident** (ECE = 0.251). In every bin accuracy exceeds confidence; for example,
#    answers with confidence 0.1–0.2 are correct 51 % of the time. This is again caused by mass leaking to nested spans. Renormalising the confidence
#    over the Top-10 list fixes most of it (**ECE = 0.073**) but turns the top bins slightly **over-confident** (0.95 → 79 % accuracy).
#
# **Practical consequence.** The confidence *margin* p₁ − p₂ is a reliable uncertainty signal. When it is small, a deployed system should show
# the top 2–3 candidates, which recovers most near-misses since Recall@3 = 0.685, or hand the list to a generative reader instead of committing to one span.
# Neither the raw nor the renormalised score should be read as a probability of correctness without post-hoc calibration such as temperature scaling or isotonic regression.

# %%
summary.round(4).to_csv(OUT / "rank_metrics_summary.csv")
curve_tbl.to_csv(OUT / "recall_at_k_curve.csv", index=False)
print("Artifacts written to", OUT.resolve())
for p in sorted(OUT.iterdir()):
    print("  ", p.name)

# %% [markdown]
# ## Remote Lab evidence (BITS CSIS Virtual Lab – Prayogshala)
#
# Pipeline A was run end to end in the BITS CSIS Virtual Lab (Prayogshala) Jupyter. The lab machine has no usable GPU, so it ran on the CPU in full precision. Small numerical differences from the fp16 GPU run used for this notebook change the null-bias α picked by the tolerance rule (0.0126 in the lab vs 0.02 here) and shift a few counts slightly (e.g. 546 vs 580 rank-2 near-misses). Pipeline B could not be run in the lab (C9); see the evidence section of the Part B notebook.
#
# **C1 – Part A configuration cell run in the lab: `device: cpu` (no GPU available).**
#
# ![C1_virtual_lab_partA_setup_cpu_only](screenshots/C1_virtual_lab_partA_setup_cpu_only.png)
#
# **C2 – CoQA validation split loaded in the lab: 500 stories, 7,983 questions.**
#
# ![C2_virtual_lab_partA_data_loading](screenshots/C2_virtual_lab_partA_data_loading.png)
#
# **C3 – Label audit of the 300 synthetic unanswerable questions (267 verified).**
#
# ![C3_virtual_lab_partA_label_audit](screenshots/C3_virtual_lab_partA_label_audit.png)
#
# **C4 – Null-bias calibration on the train split.**
#
# ![C4_virtual_lab_partA_alpha_calibration](screenshots/C4_virtual_lab_partA_alpha_calibration.png)
#
# **C5 – No-answer flag rates and precision/recall trade-off.**
#
# ![C5_virtual_lab_partA_no_answer_flag](screenshots/C5_virtual_lab_partA_no_answer_flag.png)
#
# **C6 – Rank-2 near-miss analysis.**
#
# ![C6_virtual_lab_partA_near_misses](screenshots/C6_virtual_lab_partA_near_misses.png)
#
# **C7 – Confidence calibration and confidence by rank of the first relevant answer.**
#
# ![C7_virtual_lab_partA_confidence_calibration](screenshots/C7_virtual_lab_partA_confidence_calibration.png)
#
# **C8 – Output files written by the lab run (`outputs/partA`).**
#
# ![C8_virtual_lab_partA_outputs_folder](screenshots/C8_virtual_lab_partA_outputs_folder.png)
