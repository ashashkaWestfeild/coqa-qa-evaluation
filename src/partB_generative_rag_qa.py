# %% [markdown]
# # Assignment 1 (PS24) — Part B: Generative / RAG QA Pipeline & Evaluation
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
# **Dataset:** `stanfordnlp/coqa` (validation split)
# **LLM infrastructure:** local **Ollama** server on an RTX 4060 Laptop GPU (8 GB)
#
# | Role | Model | Why |
# |---|---|---|
# | Retriever (dense embeddings) | `bge-m3` (568M, 1024-d) | strong multilingual dense retriever, runs locally |
# | **Generator** (decoder-only) | `qwen3:8b` | 8B instruction-tuned decoder, Llama-3-8B class, fits in 8 GB |
# | **Judge** (LLM-as-a-Judge) | `qwen3.5:9b` | a **different, newer** model, to reduce self-preference bias |
#
# ## Pipeline B architecture
# ```
#                       ┌────────────── offline indexing ───────────────┐
#  CoQA story  ──► sentence splitter ──► 3-sentence chunks (stride 2) ──► bge-m3 embeddings
#                                                                            │
#  history + Q_t ──► bge-m3 query embedding ──► cosine top-3 chunks ─────────┘
#                                                    │
#                                   prompt (context + history + question + abstention rule)
#                                                    ▼
#                                     qwen3:8b (T = 0, think = off)  ──►  final answer text
#                                                    │                     or "Unanswerable"
#                                                    ▼
#                      qwen3.5:9b judge ──► Faithfulness (claim-level NLI against retrieved context)
#                      qwen3.5:9b + bge-m3 ──► Answer Relevance (reverse-question similarity + rubric − redundancy penalty)
# ```

# %%
import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_VERBOSITY"] = "error"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
import warnings
warnings.filterwarnings("ignore")
import re, json, math, string, random, hashlib, urllib.request
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from datasets import load_dataset
import datasets
datasets.utils.logging.set_verbosity_error(); datasets.disable_progress_bars()
pd.set_option("display.max_colwidth", 90); pd.set_option("display.width", 220)
SEED = 42; random.seed(SEED); np.random.seed(SEED)

OLLAMA = "http://127.0.0.1:11434"
GEN_MODEL, JUDGE_MODEL, EMBED_MODEL = "qwen3:8b", "qwen3.5:9b", "bge-m3"
N_PER_DOMAIN = 40          # answerable questions sampled per domain (5 domains -> 200)
N_ADVERSARIAL = 50         # synthetic unanswerable (question paired with a foreign story)
TOP_CHUNKS, CHUNK_SENTS, CHUNK_STRIDE = 3, 3, 2
HISTORY_TURNS = 2
UNANSWERABLE = "Unanswerable"

OUT = Path("outputs/partB"); OUT.mkdir(parents=True, exist_ok=True)
CACHE_FILE = OUT / "llm_cache.jsonl"

def _post(path, body, timeout=900):
    req = urllib.request.Request(OLLAMA + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())

print("Ollama version:", json.loads(urllib.request.urlopen(OLLAMA + "/api/version").read())["version"])
print("Local models:", [m["name"] for m in json.loads(urllib.request.urlopen(OLLAMA + "/api/tags").read())["models"]])

# %% [markdown]
# ### LLM client with a persistent cache
# All calls are deterministic (temperature 0) and cached on disk keyed by a hash of the request. Re-running the notebook
# reproduces the same numbers without re-querying the models.

# %%
_cache = {}
if CACHE_FILE.exists():
    for line in open(CACHE_FILE, encoding="utf-8"):
        d = json.loads(line); _cache[d["key"]] = d["value"]
print("cached LLM/embedding calls:", len(_cache))

def _key(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def _store(k, v):
    _cache[k] = v
    with open(CACHE_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps({"key": k, "value": v}, ensure_ascii=False) + "\n")

def chat(model, system, user, schema=None, num_predict=512):
    body = {"model": model, "stream": False, "think": False, "keep_alive": "30m",
            "options": {"temperature": 0, "seed": SEED, "num_ctx": 4096, "num_predict": num_predict},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if schema is not None:
        body["format"] = schema
    k = _key(body)
    if k not in _cache:
        r = _post("/api/chat", body)
        _store(k, r["message"]["content"])
    out = _cache[k]
    return json.loads(out) if schema is not None else out.strip()

def embed(texts):
    """bge-m3 embeddings (L2-normalised), cached per text."""
    res, todo = [None] * len(texts), []
    for i, t in enumerate(texts):
        k = _key({"embed": EMBED_MODEL, "t": t})
        if k in _cache: res[i] = _cache[k]
        else: todo.append(i)
    for b in range(0, len(todo), 64):
        idx = todo[b:b + 64]
        vecs = _post("/api/embed", {"model": EMBED_MODEL, "input": [texts[i] for i in idx], "keep_alive": "30m"})["embeddings"]
        for i, v in zip(idx, vecs):
            v = (np.array(v) / np.linalg.norm(v)).round(6).tolist()
            _store(_key({"embed": EMBED_MODEL, "t": texts[i]}), v); res[i] = v
    return np.array(res)

# %% [markdown]
# ## 1. Evaluation sample
# The test set is stratified, and each LLM call costs a few seconds on a laptop GPU:
# * **200 answerable** questions, 40 per domain, *including yes/no* questions, which a generator can answer
# * **all 67 natural unanswerable** questions (`unknown`)
# * **50 adversarial unanswerable** questions (answerable question + story from another domain), as in Part A

# %%
def normalize_answer(s):
    s = s.lower(); s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s); return " ".join(s.split())

def token_f1(pred, gold):
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g: return float(p == g)
    c = sum((Counter(p) & Counter(g)).values())
    if c == 0: return 0.0
    pr, rc = c / len(p), c / len(g); return 2 * pr * rc / (pr + rc)

def answer_type(a):
    n = normalize_answer(a)
    return "unknown" if n in ("unknown", "unknow") else "yes/no" if n in ("yes", "no") else "span"

rows = []
for sid, ex in enumerate(load_dataset("stanfordnlp/coqa", split="validation")):
    qs, A = ex["questions"], ex["answers"]
    for t, (q, a, s, e) in enumerate(zip(qs, A["input_text"], A["answer_start"], A["answer_end"])):
        rows.append(dict(story_id=sid, turn=t + 1, source=ex["source"], story=ex["story"], question=q, answer=a,
                         r_start=s, r_end=e, history=[(qs[i], A["input_text"][i]) for i in range(t)], atype=answer_type(a)))
val = pd.DataFrame(rows)

answerable = val[val.atype != "unknown"].groupby("source").sample(N_PER_DOMAIN, random_state=SEED)
natural_unk = val[val.atype == "unknown"]
rng = np.random.default_rng(SEED)
by_src = {s: g.drop_duplicates("story_id")[["story_id", "story"]].values.tolist() for s, g in val.groupby("source")}
adv = []
for _, r in val[(val.atype == "span") & (val.turn > 1)].sample(N_ADVERSARIAL, random_state=SEED + 7).iterrows():
    o = rng.choice([s for s in by_src if s != r.source]); sid, story = by_src[o][rng.integers(len(by_src[o]))]
    adv.append(dict(story_id=sid, turn=0, source=f"adv:{o}", story=story, question=r.question, answer="unknown",
                    r_start=-1, r_end=-1, history=[], atype="unknown"))
eval_df = pd.concat([answerable.assign(split="answerable"), natural_unk.assign(split="natural-unknown"),
                     pd.DataFrame(adv).assign(split="adversarial")], ignore_index=True)
eval_df["uid"] = range(len(eval_df))
display(eval_df.groupby(["split", "atype"]).size().to_frame("N"))

# %% [markdown]
# ## 2. Retrieval: chunking and dense retrieval with bge-m3
# Each story is split into overlapping 3-sentence chunks (stride 2). The query is the last two conversation turns plus the
# current question, so pronouns such as "*she*" can still find the right chunk. The top 3 chunks, kept in document order, form the context.
# **Context recall** is the share of answerable questions whose gold *rationale* (CoQA's highlighted evidence span) is at least 50 % covered by the retrieved chunks.

# %%
def chunk_story(story):
    spans = []
    for m in re.finditer(r"[^.!?\n]+(?:[.!?]+[\"')\]]*|\n|$)", story):
        if m.group().strip(): spans.append((m.start(), m.end()))
    chunks = []
    for i in range(0, max(len(spans) - CHUNK_SENTS, 0) + 1, CHUNK_STRIDE):
        s, e = spans[i][0], spans[min(i + CHUNK_SENTS, len(spans)) - 1][1]
        chunks.append(dict(start=s, end=e, text=" ".join(story[s:e].split())))
    if spans and chunks[-1]["end"] < spans[-1][1]:                     # make sure the tail is covered
        s = spans[max(len(spans) - CHUNK_SENTS, 0)][0]; chunks.append(dict(start=s, end=spans[-1][1], text=" ".join(story[s:].split())))
    return chunks

story_chunks = {sid: chunk_story(st) for sid, st in eval_df.drop_duplicates("story_id")[["story_id", "story"]].values}
all_chunk_texts = [c["text"] for cs in story_chunks.values() for c in cs]
_ = embed(all_chunk_texts)
print(f"{len(story_chunks)} stories -> {len(all_chunk_texts)} chunks embedded "
      f"(avg {len(all_chunk_texts)/len(story_chunks):.1f} chunks/story)")

def build_query(question, history):
    return " ".join([f"{q} {a}" for q, a in history[-HISTORY_TURNS:]] + [question])

def retrieve(row):
    chunks = story_chunks[row.story_id]
    C = embed([c["text"] for c in chunks]); qv = embed([build_query(row.question, row.history)])[0]
    sims = C @ qv
    top = sorted(np.argsort(-sims)[:TOP_CHUNKS])                          # keep document order
    return [dict(chunks[i], score=float(sims[i])) for i in top]

eval_df["retrieved"] = eval_df.apply(retrieve, axis=1)
eval_df["context"] = eval_df.retrieved.map(lambda rs: "\n".join(f"[{i+1}] {c['text']}" for i, c in enumerate(rs)))

def rationale_coverage(row):
    if row.r_start < 0: return np.nan
    covered = set()
    for c in row.retrieved: covered |= set(range(max(c["start"], row.r_start), min(c["end"], row.r_end)))
    return len(covered) / max(row.r_end - row.r_start, 1)
eval_df["rationale_cov"] = eval_df.apply(rationale_coverage, axis=1)
print(f"Context recall (rationale >= 50% covered) on answerable questions: {(eval_df.rationale_cov >= 0.5).sum()}/"
      f"{eval_df.rationale_cov.notna().sum()} = {(eval_df.rationale_cov.dropna() >= 0.5).mean():.3f}")

# %% [markdown]
# ## 3. Generation with qwen3:8b, prompted to state "Unanswerable"

# %%
GEN_SYSTEM = """You are a careful reading-comprehension assistant taking part in a conversation about a document.
Rules:
1. Use ONLY the information in the CONTEXT passages. Never use outside knowledge or guess.
2. Use the CONVERSATION SO FAR to resolve pronouns and elliptical questions.
3. Answer briefly and directly, like a person replying in a conversation (usually a short phrase of 1-10 words).
   For yes/no questions start with "Yes" or "No".
4. If the CONTEXT does not contain the information needed to answer, reply with exactly: Unanswerable"""

def gen_prompt(row):
    hist = "\n".join(f"Q: {q}\nA: {a}" for q, a in row.history[-HISTORY_TURNS:]) or "(none)"
    return f"CONTEXT:\n{row.context}\n\nCONVERSATION SO FAR:\n{hist}\n\nQUESTION: {row.question}\nANSWER:"

def is_unanswerable(ans):
    return normalize_answer(ans).startswith("unanswerable")

eval_df["generated"] = [chat(GEN_MODEL, GEN_SYSTEM, gen_prompt(r), num_predict=64) for r in eval_df.itertuples()]
eval_df["unanswerable_flag"] = eval_df.generated.map(is_unanswerable)
print(f"answers generated for {len(eval_df)} questions; flagged Unanswerable: {eval_df.unanswerable_flag.sum()}")

# %% [markdown]
# ### 3.1 Execution log: input context, generated responses and "Unanswerable" flags

# %%
def log_item(r, width=110):
    print("=" * width)
    print(f"uid={r.uid} | split={r.split} | domain={r.source} | turn={r.turn}")
    print("RETRIEVED CONTEXT:")
    for line in r.context.split("\n"):
        print("   ", line[:width * 2])
    print("HISTORY  :", " | ".join(f"Q: {q} A: {a}" for q, a in r.history[-HISTORY_TURNS:]) or "(none)")
    print("QUESTION :", r.question)
    print("GENERATED:", r.generated, "   <-- UNANSWERABLE FLAG" if r.unanswerable_flag else "")
    print("GOLD     :", r.answer)

show = pd.concat([eval_df[eval_df.split == "answerable"].sample(4, random_state=3),
                  eval_df[(eval_df.split == "natural-unknown")].sample(2, random_state=3),
                  eval_df[eval_df.split == "adversarial"].sample(2, random_state=3)])
for r in show.itertuples():
    log_item(r)

with open(OUT / "pipelineB_execution_log.txt", "w", encoding="utf-8") as f:
    for r in eval_df.itertuples():
        f.write(f"[uid {r.uid}] split={r.split} domain={r.source}\nCONTEXT:\n{r.context}\n"
                f"HISTORY: {r.history[-HISTORY_TURNS:]}\nQUESTION: {r.question}\nGENERATED: {r.generated}"
                f"{'  [UNANSWERABLE FLAG]' if r.unanswerable_flag else ''}\nGOLD: {r.answer}\n\n")
print("\nfull log ->", OUT / "pipelineB_execution_log.txt")

# %% [markdown]
# ### 3.2 Reference-based scores and the unanswerable flag
# CoQA token-F1/EM against the human gold answers. A prediction of "Unanswerable" is mapped to `unknown`.

# %%
eval_df["pred"] = np.where(eval_df.unanswerable_flag, "unknown", eval_df.generated)
eval_df["f1"] = [token_f1(p, g) for p, g in zip(eval_df.pred, eval_df.answer)]
eval_df["em"] = [float(normalize_answer(p) == normalize_answer(g)) for p, g in zip(eval_df.pred, eval_df.answer)]
ref = eval_df.groupby(["split", "atype"]).agg(N=("f1", "size"), EM=("em", "mean"), F1=("f1", "mean"),
                                              unanswerable_rate=("unanswerable_flag", "mean")).round(3)
display(ref)
yt, yp = (eval_df.atype == "unknown").values, eval_df.unanswerable_flag.values
tp, fp, fn = (yt & yp).sum(), (~yt & yp).sum(), (yt & ~yp).sum()
P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
print(f"'Unanswerable' flag, all 317 (incl. 50 synthetic): precision={P:.3f} recall={R:.3f} F1={2*P*R/max(P+R,1e-9):.3f} (TP={tp}, FP={fp}, FN={fn})")
nm = (eval_df.split != "adversarial").values
tpn, fpn, fnn = (yt & yp & nm).sum(), (~yt & yp & nm).sum(), (yt & ~yp & nm).sum()
Pn, Rn = tpn / max(tpn + fpn, 1), tpn / max(tpn + fnn, 1)
print(f"'Unanswerable' flag, natural 267 only          : precision={Pn:.3f} recall={Rn:.3f} F1={2*Pn*Rn/max(Pn+Rn,1e-9):.3f} (TP={tpn}, FP={fpn}, FN={fnn})")
cov_ok = eval_df[(eval_df.split == "answerable")]
print("False 'Unanswerable' rate on answerable questions | rationale retrieved: "
      f"{cov_ok[cov_ok.rationale_cov >= .5].unanswerable_flag.mean():.3f} | rationale NOT retrieved: "
      f"{cov_ok[cov_ok.rationale_cov < .5].unanswerable_flag.mean():.3f}")

# label audit of the synthetic items (same check as Part A §1.1)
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
adv_rows = eval_df[eval_df.split == "adversarial"]
aud = [chat(JUDGE_MODEL, AUDIT_SYSTEM, audit_prompt(r.story, r.question), AUDIT_SCHEMA, num_predict=256) for r in adv_rows.itertuples()]
eval_df["verified_unanswerable"] = pd.Series([a["verdict"] == "NOT_ANSWERABLE" for a in aud], index=adv_rows.index).reindex(eval_df.index)
ver, rest = eval_df[eval_df.verified_unanswerable == True], eval_df[eval_df.verified_unanswerable == False]
print(f"Label audit: {len(ver)} of {len(adv_rows)} synthetic questions verified unanswerable. The system abstained on "
      f"{ver.unanswerable_flag.mean():.1%} of the verified ones" + (f" and {rest.unanswerable_flag.mean():.1%} of the {len(rest)} others." if len(rest) else "."))

# %% [markdown]
# ## 4. Metric-validation set (stress test)
# Before trusting the metrics, we check that they react to known failure modes. We take 25 answerable questions where the system
# answer was correct (F1 ≥ 0.5) and build five controlled variants of each answer:
#
# | Variant | Construction | Expected Faithfulness | Expected Relevance |
# |---|---|---|---|
# | `original` | system answer | high | high |
# | `off_topic` | gold answer to a *different* turn of the same story: fluent and grounded, but misses the question | high *if checked in isolation*; see §10 | **low** |
# | `circular` | restates the question without answering it | n/a | **low** |
# | `redundant` | correct answer padded with repetition | high | **penalised** |
# | `hallucinated` | gold answer taken from a *different story* | **low** | medium |

# %%
ok = eval_df[(eval_df.split == "answerable") & (eval_df.f1 >= 0.5) & (~eval_df.unanswerable_flag) & (eval_df.atype == "span")]
stress_src = ok.sample(min(25, len(ok)), random_state=SEED)
other_story_answers = val[(val.atype == "span")]
stress = []
for r in stress_src.itertuples():
    same_story = val[(val.story_id == r.story_id) & (val.turn != r.turn) & (val.atype == "span")]
    off = same_story.sample(1, random_state=r.uid).answer.iloc[0]
    hall = other_story_answers[other_story_answers.story_id != r.story_id].sample(1, random_state=r.uid).answer.iloc[0]
    q = r.question.rstrip(" ?")
    variants = {
        "original": r.generated,
        "off_topic": off[0].upper() + off[1:] + ".",
        "circular": f"Well, {q[0].lower() + q[1:]} is exactly what the question is asking about, so that is the answer to {q[0].lower() + q[1:]}.",
        "redundant": f"{r.generated}. To repeat, {r.generated}. In other words, the answer is {r.generated}, which is {r.generated}.",
        "hallucinated": hall[0].upper() + hall[1:] + ".",
    }
    for v, a in variants.items():
        stress.append(dict(uid=f"S{r.uid}-{v}", variant=v, story_id=r.story_id, question=r.question, history=r.history,
                           context=r.context, generated=a, answer=r.answer))
stress_df = pd.DataFrame(stress)
display(stress_df[stress_df.uid.str.startswith(f"S{stress_src.uid.iloc[0]}-")][["variant", "question", "generated"]])

# %% [markdown]
# ## 5. Faithfulness (groundedness) with an LLM-as-a-Judge
#
# **Method** (claim-level natural-language inference, as in RAGAS faithfulness and FActScore):
# 1. The judge (`qwen3.5:9b`) breaks the answer into atomic, self-contained claims. The question is used only to make a short answer self-contained, so "*white*" becomes "*Cotton was white*".
# 2. For each claim, the judge writes a short justification and then a verdict, **SUPPORTED** or **NOT_SUPPORTED**, using the **retrieved context only**. The reasoning comes before the verdict, a chain-of-thought-then-decide pattern.
# 3. $\text{Faithfulness} = \dfrac{\#\text{supported claims}}{\#\text{claims}} \in [0,1]$
#
# An **"Unanswerable"** output is turned into the claim *"the context does not contain the information needed to answer the question"*.
# The judge verifies it like any other claim, so the score also rewards *justified* abstentions and penalises lazy ones.
#
# **What this score does and does not measure.** (i) It is grounding in the **retrieved** context, as the task defines faithfulness. An abstention after a
# retrieval miss is therefore *faithful*: the generator did the right thing with what it saw. §5.1 checks abstentions against the full story separately.
# (ii) Because a bare answer such as "*white*" cannot be checked on its own, the question is used to form the claim. The score is therefore
# *answer-to-question groundedness*: a grounded string that answers a different question can fail (see §10.2, finding 3).

# %%
FAITH_SYSTEM = """You are a meticulous fact-checking judge. You verify whether an ANSWER is fully grounded in a CONTEXT.
You must ignore your own world knowledge: a claim is SUPPORTED only if the CONTEXT states it or it follows directly
from the CONTEXT. Claims that are plausible but not stated in the CONTEXT are NOT_SUPPORTED."""

FAITH_SCHEMA = {"type": "object", "properties": {"claims": {"type": "array", "items": {"type": "object", "properties": {
    "claim": {"type": "string"}, "reasoning": {"type": "string"},
    "verdict": {"type": "string", "enum": ["SUPPORTED", "NOT_SUPPORTED"]}}, "required": ["claim", "reasoning", "verdict"]}}},
    "required": ["claims"]}

def faith_prompt(context, question, answer):
    if is_unanswerable(answer):
        answer = "Unanswerable (i.e. the context does not contain the information needed to answer the question)"
    return f"""CONTEXT:
{context}

QUESTION (only to interpret the answer): {question}
ANSWER: {answer}

Step 1: Decompose the ANSWER into atomic, self-contained factual claims (use the question to make short answers
self-contained, e.g. Q "What color was Cotton?" A "white" -> "Cotton was white."). If the answer says the question is
unanswerable, produce exactly one claim: "The context does not contain the information needed to answer the question."
Step 2: For each claim, write a one-sentence reasoning that quotes or points to the relevant CONTEXT, then give the verdict.
Return JSON."""

def faithfulness(context, question, answer):
    out = chat(JUDGE_MODEL, FAITH_SYSTEM, faith_prompt(context, question, answer), FAITH_SCHEMA)
    claims = out.get("claims", [])
    if not claims: return 0.0, out
    return sum(c["verdict"] == "SUPPORTED" for c in claims) / len(claims), out

for df in (eval_df, stress_df):
    res = [faithfulness(r.context, r.question, r.generated) for r in df.itertuples()]
    df["faithfulness"] = [s for s, _ in res]; df["faith_judge"] = [o for _, o in res]
print(f"faithfulness judged for {len(eval_df) + len(stress_df)} answers")

ex = eval_df[eval_df.split == "answerable"].sort_values("faithfulness").iloc[0]
print("\nExample judge trace (lowest-faithfulness answerable item):")
print("Q:", ex.question, "| A:", ex.generated, "| gold:", ex.answer)
print(json.dumps(ex.faith_judge, indent=2, ensure_ascii=False)[:1500])

# %% [markdown]
# ### 5.1 Were the abstentions right about the *document*? (re-judged against the full story)
# Abstention faithfulness above is measured against the top-3 chunks the generator saw. It cannot tell a document that lacks the answer from a retriever
# that missed it. Here every "Unanswerable" output is judged again by the same claim-level judge, this time with the **full story** as context.

# %%
abst = eval_df[eval_df.unanswerable_flag].copy()
abst["supported_by_story"] = [faithfulness(r.story, r.question, r.generated)[0] for r in abst.itertuples()]
eval_df["abstention_vs_story"] = abst.supported_by_story.reindex(eval_df.index)
abst_tbl = abst.groupby("split").agg(abstentions=("uid", "size"),
                                     justified_by_retrieved_context=("faithfulness", "mean"),
                                     justified_by_full_story=("supported_by_story", "mean"))
abst_tbl.loc["natural (answerable + natural-unknown)"] = [
    (abst.split != "adversarial").sum(), abst[abst.split != "adversarial"].faithfulness.mean(),
    abst[abst.split != "adversarial"].supported_by_story.mean()]
display(abst_tbl.round(3))
fa = abst[abst.split == "answerable"]
print(f"False abstentions on answerable questions: {len(fa)}. The judge agrees the full story lacks the answer for "
      f"{int((fa.supported_by_story == 1).sum())} of them, against {int((fa.faithfulness == 1).sum())} when only the retrieved chunks are shown.")

# %% [markdown]
# ## 6. Answer Relevance
#
# Relevance should measure how well the answer **addresses the user's question**, regardless of the context. Two
# independent signals are combined, then a deterministic penalty is applied for redundant or circular phrasing:
#
# **(a) Reverse-question similarity, $AR_{sim}$** (RAGAS answer relevancy). The judge sees **only the answer** and the previous
# conversation turns, never the actual question or the context, and writes $n=3$ questions the answer would directly respond to.
# $AR_{sim}=\frac1n\sum_i \cos\big(E(q_i),E(q)\big)$ with `bge-m3` embeddings $E$. An answer that misses the question produces
# reverse questions about something else, so the similarity drops. A non-committal answer is scored 0.
#
# *Exception: bare Yes/No answers.* "No" could answer any yes/no question, so its reverse questions carry no information about which question
# was asked: the judge writes "*Is that correct?*" and often flags the answer as non-committal. Of the 17 natural answers flagged non-committal,
# 16 are correct "Yes"/"No" replies, so the zero rule would penalise exactly the answers CoQA prefers (§10.3). For an answer that is just "Yes"/"No" (at most 3 words), $AR_{sim}$ is therefore treated as **undefined** and AR uses the rubric alone.
#
# **(b) Rubric judge, $AR_{judge}$.** The judge sees the question and the answer, but not the context, and rates how directly the answer addresses
# the core of the question on a 1–5 scale, with flags for *misses the core question*, *redundant* and *circular*. This is mapped to $[0,1]$ by $(s-1)/4$.
#
# **(c) Redundancy/circularity penalty, $P$** (deterministic, so it cannot be gamed by judge leniency):
# * repetition $= 1-\dfrac{\#\text{unique word trigrams}}{\#\text{word trigrams}}$
# * circularity $= $ share of the answer's content words copied from the question, applied only when the answer adds fewer than 2 new content words
# * $P=\min\big(1,\ \text{repetition}+0.5\cdot\text{circularity}\big)$
#
# $$AR=\Big(\tfrac12 AR_{sim}+\tfrac12 AR_{judge}\Big)\,(1-P)\qquad\text{or}\qquad AR=AR_{judge}\,(1-P)\ \text{ for a bare Yes/No answer}$$
#
# AR is reported for questions the system **answered**. Abstentions are judged by the Unanswerable precision and recall, and by faithfulness.

# %%
REVQ_SYSTEM = "You reverse-engineer conversations. Given an answer, you infer which question it is answering."
REVQ_SCHEMA = {"type": "object", "properties": {"noncommittal": {"type": "boolean"},
               "questions": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 3}},
               "required": ["noncommittal", "questions"]}

def revq_prompt(history, answer):
    hist = "\n".join(f"Q: {q}\nA: {a}" for q, a in history[-HISTORY_TURNS:]) or "(none)"
    return f"""CONVERSATION SO FAR:
{hist}

NEXT ANSWER GIVEN: {answer}

Write 3 different short questions that the NEXT ANSWER would be a direct, natural response to (as the next turn of this
conversation). Also set "noncommittal" to true if the answer is evasive, vague or does not commit to any information
(e.g. "I don't know", "it depends", restating the question), else false. Return JSON."""

RUBRIC_SYSTEM = """You are a strict judge of ANSWER RELEVANCE in a conversational QA system. You judge only whether the answer
addresses the user's question - NOT whether it is factually correct (you are not given the source document)."""
RUBRIC_SCHEMA = {"type": "object", "properties": {
    "reasoning": {"type": "string"},
    "misses_core_question": {"type": "boolean"}, "redundant": {"type": "boolean"}, "circular": {"type": "boolean"},
    "score": {"type": "integer", "enum": [1, 2, 3, 4, 5]}},
    "required": ["reasoning", "misses_core_question", "redundant", "circular", "score"]}

def rubric_prompt(history, question, answer):
    hist = "\n".join(f"Q: {q}\nA: {a}" for q, a in history[-HISTORY_TURNS:]) or "(none)"
    return f"""CONVERSATION SO FAR:
{hist}

QUESTION: {question}
ANSWER: {answer}

Rate how well the ANSWER addresses the QUESTION:
5 = directly and concisely answers exactly what was asked
4 = answers the question with minor extra or missing detail
3 = partially addresses it, or answers with noticeable padding / repetition
2 = mostly misses the core of the question, or is circular / heavily redundant
1 = does not address the question at all (off-topic, evasive, or merely restates the question)
Flags: misses_core_question (fluent but about something else), redundant (repeats itself),
circular (restates the question instead of answering). Give a one-sentence reasoning first. Return JSON."""

STOP = set("a an the of to in on at for and or but is are was were be been being do does did what who whom whose which when "
           "where why how that this these those it its he she they them his her their i you we me my your our with by from as "
           "about into than then so if not no yes there here have has had will would can could should".split())

def redundancy_penalty(question, answer):
    toks = normalize_answer(answer).split()
    tri = [tuple(toks[i:i + 3]) for i in range(len(toks) - 2)]
    repetition = 1 - len(set(tri)) / len(tri) if len(tri) >= 2 else 0.0
    content = [t for t in toks if t not in STOP]
    qset = set(normalize_answer(question).split())
    new = [t for t in content if t not in qset]
    circularity = (1 - len(new) / len(content)) if content and len(set(new)) < 2 else 0.0
    return min(1.0, repetition + 0.5 * circularity), repetition, circularity

def bare_yes_no(answer):
    t = normalize_answer(answer).split()
    return bool(t) and t[0] in ("yes", "no") and len(t) <= 3

def answer_relevance(df):
    answered = ~df.generated.map(is_unanswerable)
    revq = [chat(JUDGE_MODEL, REVQ_SYSTEM, revq_prompt(r.history, r.generated), REVQ_SCHEMA) if a else None
            for r, a in zip(df.itertuples(), answered)]
    rub = [chat(JUDGE_MODEL, RUBRIC_SYSTEM, rubric_prompt(r.history, r.question, r.generated), RUBRIC_SCHEMA) if a else None
           for r, a in zip(df.itertuples(), answered)]
    sims = []
    for r, rq in zip(df.itertuples(), revq):
        if rq is None or bare_yes_no(r.generated): sims.append(np.nan); continue      # undefined for bare Yes/No
        if rq["noncommittal"] or not rq["questions"]: sims.append(0.0); continue
        E = embed(rq["questions"][:3]); qv = embed([r.question])[0]
        sims.append(float(np.mean(E @ qv)))
    df["revq"], df["rubric"], df["AR_sim"] = revq, rub, sims
    df["AR_judge"] = [(x["score"] - 1) / 4 if x else np.nan for x in rub]
    pen = [redundancy_penalty(q, a) if ok else (np.nan, np.nan, np.nan) for q, a, ok in zip(df.question, df.generated, answered)]
    df["penalty"], df["repetition"], df["circularity"] = zip(*pen)
    base = np.where(df.AR_sim.isna(), df.AR_judge, 0.5 * df.AR_sim + 0.5 * df.AR_judge)
    df["answer_relevance"] = base * (1 - df.penalty)
    return df

eval_df = answer_relevance(eval_df); stress_df = answer_relevance(stress_df)
_a = eval_df[~eval_df.unanswerable_flag]
_nc = _a.revq.map(lambda x: bool(x and x["noncommittal"]))
print(f"answer relevance computed for {len(_a)} answered questions and {len(stress_df)} stress-test variants")
print(f"bare Yes/No answers (AR = rubric only): {int(_a.generated.map(bare_yes_no).sum())} | flagged non-committal by the reverse-question judge: "
      f"{int(_nc.sum())}, of which bare Yes/No: {int((_nc & _a.generated.map(bare_yes_no)).sum())}")
r0 = eval_df[eval_df.revq.notna()].iloc[0]
print("Example — Q:", r0.question, "| A:", r0.generated)
print("  reverse questions:", r0.revq["questions"], f"-> AR_sim={r0.AR_sim:.3f}")
print("  rubric:", r0.rubric, f"-> AR_judge={r0.AR_judge:.2f} | penalty={r0.penalty:.2f} | AR={r0.answer_relevance:.3f}")

# %% [markdown]
# ## 7. Final evaluation scores: Faithfulness and Answer Relevance
# The **headline is the natural CoQA set (267 questions)**. The 50 synthetic adversarial questions mostly score by abstaining, so they are shown
# on their own row and are only included in the "all 317" row for completeness.

# %%
eval_df["answered"] = ~eval_df.unanswerable_flag
def agg(g):
    a = g[g.answered]
    return pd.Series({"N": len(g), "answered": len(a), "Faithfulness (all)": g.faithfulness.mean(),
                      "Faithfulness (answered)": a.faithfulness.mean() if len(a) else np.nan,
                      "Faithfulness (abstentions)": g[~g.answered].faithfulness.mean() if (~g.answered).any() else np.nan,
                      "AR_sim": a.AR_sim.mean(), "AR_judge": a.AR_judge.mean(), "penalty": a.penalty.mean(),
                      "Answer Relevance": a.answer_relevance.mean(), "token-F1 vs gold": g.f1.mean()})
natural = eval_df[eval_df.split != "adversarial"]
final = pd.concat([agg(natural).to_frame("NATURAL CoQA (headline)").T,
                   agg(eval_df).to_frame("all 317 (incl. 50 synthetic)").T, eval_df.groupby("split").apply(agg)])
display(final.round(3))
final.round(4).to_csv(OUT / "pipelineB_final_scores.csv")
print(f"\n>>> FINAL (natural CoQA, {len(natural)} questions): Faithfulness = {natural.faithfulness.mean():.3f} "
      f"(answered only: {natural[natural.answered].faithfulness.mean():.3f}) | "
      f"Answer Relevance (answered) = {natural[natural.answered].answer_relevance.mean():.3f}")
display(eval_df[eval_df.split == "answerable"].groupby("source").apply(agg)[["N", "Faithfulness (all)", "Answer Relevance", "token-F1 vs gold"]].round(3))

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
ax = axes[0]
ax.hist([eval_df[eval_df.answered].faithfulness, eval_df[~eval_df.answered].faithfulness], bins=np.linspace(0, 1, 11),
        label=["answered", "abstained (Unanswerable)"], stacked=True)
ax.set(title="Faithfulness distribution", xlabel="faithfulness", ylabel="# questions"); ax.legend()
ax = axes[1]
a = eval_df[eval_df.answered]
ax.hist([a.AR_sim, a.AR_judge, a.answer_relevance], bins=np.linspace(0, 1, 11), label=["AR_sim", "AR_judge", "AR (combined)"])
ax.set(title="Answer-relevance components (answered)", xlabel="score"); ax.legend()
ax = axes[2]
for s, m in zip(["answerable", "natural-unknown", "adversarial"], ["o", "^", "s"]):
    g = a[a.split == s]
    ax.scatter(g.answer_relevance, g.faithfulness + np.random.uniform(-.02, .02, len(g)), marker=m, alpha=.6, label=s)
ax.set(title="Faithfulness vs Answer Relevance", xlabel="answer relevance", ylabel="faithfulness (jittered)"); ax.legend()
plt.tight_layout(); plt.savefig(OUT / "pipelineB_score_distributions.png", dpi=150); plt.show()

# %% [markdown]
# ## 8. Do the metrics catch the failure modes they should? (stress-test results)

# %%
st = stress_df.groupby("variant").agg(faithfulness=("faithfulness", "mean"), AR_sim=("AR_sim", "mean"), AR_judge=("AR_judge", "mean"),
                                      penalty=("penalty", "mean"), answer_relevance=("answer_relevance", "mean"),
                                      gold_F1=("generated", lambda s: np.mean([token_f1(x, g) for x, g in zip(s, stress_df.loc[s.index, "answer"])])))
st = st.loc[["original", "off_topic", "circular", "redundant", "hallucinated"]]
display(st.round(3))
fig, ax = plt.subplots(figsize=(10, 4))
st[["faithfulness", "AR_sim", "AR_judge", "answer_relevance"]].plot.bar(ax=ax, rot=0)
ax.set(title="Metric response to controlled answer perturbations (25 items each)", ylabel="mean score", ylim=(0, 1.05))
ax.grid(alpha=.3, axis="y"); plt.tight_layout(); plt.savefig(OUT / "metric_stress_test.png", dpi=150); plt.show()
for v in ["off_topic", "circular", "redundant", "hallucinated"]:
    d = stress_df[stress_df.variant == v].answer_relevance.values - stress_df[stress_df.variant == "original"].answer_relevance.values
    f = stress_df[stress_df.variant == v].faithfulness.values - stress_df[stress_df.variant == "original"].faithfulness.values
    print(f"{v:<13} ΔAR vs original: {np.nanmean(d):+.3f} (AR lower in {np.mean(d < 0):.0%} of items) | "
          f"ΔFaithfulness: {np.nanmean(f):+.3f}")

# %% [markdown]
# ## 9. How well do the metrics agree with a human reference?
# **What the reference is.** No one rated these 317 answers for faithfulness or relevance. The reference is a **proxy**: token-F1 between the
# system answer and the answers CoQA's human annotators wrote, i.e. *human correctness*, not a human faithfulness or relevance rating. §9.4 strengthens
# it to four annotators. We report Spearman ρ and Kendall τ, implemented from scratch over ranks, with story-clustered bootstrap 95 % intervals.

# %%
def rankdata(x):
    x = np.asarray(x, float); order = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]: j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    return r
def spearman(a, b):
    ra, rb = rankdata(a), rankdata(b); return float(np.corrcoef(ra, rb)[0, 1])
def kendall_tau_b(a, b):
    a, b = np.asarray(a), np.asarray(b); n = len(a); C = D = Ta = Tb = 0
    for i in range(n):
        da, db = np.sign(a[i] - a[i + 1:]), np.sign(b[i] - b[i + 1:])
        C += np.sum(da * db > 0); D += np.sum(da * db < 0); Ta += np.sum((da == 0) & (db != 0)); Tb += np.sum((db == 0) & (da != 0))
    return float((C - D) / math.sqrt((C + D + Ta) * (C + D + Tb))) if (C + D) else float("nan")

def spearman_ci(a, b, clusters, B=2000, seed=SEED):
    """Story-clustered bootstrap 95% interval for Spearman's rho (pairs with a missing value are dropped)."""
    a, b, cl = np.asarray(a, float), np.asarray(b, float), np.asarray(clusters)
    ok = ~(np.isnan(a) | np.isnan(b)); a, b, cl = a[ok], b[ok], cl[ok]
    groups = [np.where(cl == c)[0] for c in np.unique(cl)]
    rng, vals = np.random.default_rng(seed), []
    for _ in range(B):
        ii = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        vals.append(spearman(a[ii], b[ii]))
    return np.nanpercentile(vals, [2.5, 97.5])

ans_items = eval_df[(eval_df.split == "answerable") & eval_df.answered].copy()
ans_items["correct"] = (ans_items.f1 >= 0.5).astype(float)
corr = []
for m in ["faithfulness", "AR_sim", "AR_judge", "answer_relevance"]:
    v = ans_items[m].notna()
    lo, hi = spearman_ci(ans_items[m], ans_items.f1, ans_items.story_id)
    corr.append(dict(metric=m, N=int(v.sum()), spearman_vs_F1=spearman(ans_items[m][v], ans_items.f1[v]), CI_low=lo, CI_high=hi,
                     kendall_vs_F1=kendall_tau_b(ans_items[m][v], ans_items.f1[v]),
                     mean_if_correct=ans_items[ans_items.correct == 1][m].mean(), mean_if_wrong=ans_items[ans_items.correct == 0][m].mean()))
corr = pd.DataFrame(corr).round(3)
display(corr)
print(f"N = {len(ans_items)} answered answerable questions; {int(ans_items.correct.sum())} judged correct by gold F1 >= 0.5. "
      "AR_sim is undefined for bare Yes/No answers, hence its smaller N.")

# %% [markdown]
# ### 9.1 Disagreement cases: where the metrics and the human reference diverge

# %%
cols = ["source", "question", "generated", "answer", "f1", "faithfulness", "answer_relevance"]
print("Faithful and relevant, yet WRONG according to the human gold answer (top 6):")
display(ans_items[(ans_items.faithfulness == 1) & (ans_items.answer_relevance > .7) & (ans_items.f1 == 0)][cols].head(6).round(2))
print("Low faithfulness, yet CORRECT according to the gold answer (judge false negatives):")
display(ans_items[(ans_items.faithfulness < 1) & (ans_items.f1 >= .5)][cols].head(6).round(2))
print("Lowest answer relevance among answered questions:")
display(eval_df[eval_df.answered].sort_values("answer_relevance")[cols].head(6).round(2))

# %% [markdown]
# ### 9.2 Diagnostic: why are some *correct* yes/no answers scored unfaithful?
# Section 9.1 lists correct "Yes"/"No" answers with faithfulness 0. The trace in §5 is one example: for "*Did he admire the temple from afar?*" → "*No*",
# the judge turned the answer into the claim "*Prince Harry climbed to the top of Xunantunich, a Mayan temple*", wrote a reasoning that quotes the
# context saying exactly that, and still gave NOT_SUPPORTED. That is a verdict that contradicts its own reasoning, and it suggests the judge may be
# confused by negated yes/no answers. **Hypothesis:** forcing the claim to carry the answer's polarity should raise the score. Only the answered yes/no
# questions are re-judged; the main scores above are left unchanged. Every affected case is listed so the result can be checked item by item.

# %%
FAITH_POLARITY_NOTE = """
IMPORTANT for yes/no answers: the claim must carry the answer's polarity. Combine the question and the answer into one
declarative statement, e.g. Q "Did she live alone?" A "No" -> "She did not live alone."; Q "Was it raining?" A "Yes" -> "It was raining."
Then judge THAT statement against the context."""

yn = eval_df[(eval_df.atype == "yes/no") & eval_df.answered & eval_df.generated.str.lower().str.match(r"^\s*(yes|no)(\W|$)")].copy()
yn["judge_polarity"] = [chat(JUDGE_MODEL, FAITH_SYSTEM, faith_prompt(r.context, r.question, r.generated) + FAITH_POLARITY_NOTE, FAITH_SCHEMA)
                        for r in yn.itertuples()]
yn["faith_polarity"] = yn.judge_polarity.map(lambda o: sum(c["verdict"] == "SUPPORTED" for c in o["claims"]) / max(len(o["claims"]), 1))
yn["correct"] = yn.f1 >= 0.5
print(f"Answered yes/no questions: {len(yn)} ({yn.correct.mean():.0%} correct vs gold)")
print(f"  mean faithfulness, original judge prompt      : {yn.faithfulness.mean():.3f}"
      f"  (correct answers scored 0: {((yn.faithfulness == 0) & yn.correct).sum()})")
print(f"  mean faithfulness, polarity-aware judge prompt: {yn.faith_polarity.mean():.3f}"
      f"  (correct answers scored 0: {((yn.faith_polarity == 0) & yn.correct).sum()})")
span_ans = eval_df[(eval_df.split == "answerable") & (eval_df.atype == "span") & eval_df.answered]
print(f"  for reference, span answers (original prompt) : {span_ans.faithfulness.mean():.3f}")
d_yn = yn.faith_polarity - yn.faithfulness
lo, hi = np.percentile([d_yn.sample(len(d_yn), replace=True, random_state=i).mean() for i in range(2000)], [2.5, 97.5])
print(f"  change in mean faithfulness: {d_yn.mean():+.3f} (bootstrap 95% CI {lo:+.3f} to {hi:+.3f}); "
      f"items that went up: {(d_yn > 0).sum()}, down: {(d_yn < 0).sum()}, unchanged: {(d_yn == 0).sum()}")
claim = lambda o: " / ".join(f"{c['claim']} [{c['verdict']}]" for c in o["claims"])
cases = yn[yn.correct & ((yn.faithfulness == 0) | (yn.faith_polarity == 0))]
print(f"\nCorrect yes/no answers scored 0 under either prompt ({len(cases)}):")
for r in cases.itertuples():
    print(f"- Q: {r.question} | A: {r.generated} | gold: {r.answer} | faithfulness {r.faithfulness:.2f} -> {r.faith_polarity:.2f}")
    print(f"    original claim(s): {claim(r.faith_judge)}")
    print(f"    polarity claim(s): {claim(r.judge_polarity)}")

# %% [markdown]
# ### 9.3 Pipeline A vs Pipeline B on the same questions
# Pipeline A's Top-K outputs (`outputs/partA/pipelineA_topk_candidates.jsonl`) are joined on (story, turn) for the natural questions in this sample.
# **This is not a like-for-like test of generation quality.** Pipeline A cannot output "yes"/"no" and uses no history (H = 0), while Pipeline B uses the
# gold history here. The gap is therefore split by answer type, and §9.7 re-runs Pipeline B with no history and with its own history. The two
# "unanswerable" flags are compared on **matched** measures (abstention rate on answerable questions, recall on unknowns) over the *same*
# questions, because precision depends on how many unanswerable questions a test set contains.

# %%
pa_path = Path("outputs/partA/pipelineA_topk_candidates.jsonl")
if pa_path.exists():
    pa = {}
    for line in open(pa_path, encoding="utf-8"):
        d = json.loads(line)
        if d["split"] == "natural":
            top = d["topk"][0]
            pa[(d["story_id"], d["turn"])] = "unknown" if top["no_answer_flag"] else top["text"]
    nat = eval_df[eval_df.split != "adversarial"].copy()
    nat["predA"] = [pa.get((s, t)) for s, t in zip(nat.story_id, nat.turn)]
    nat = nat[nat.predA.notna()]
    nat["f1_A"] = [token_f1(p, g) for p, g in zip(nat.predA, nat.answer)]
    cmp = nat.groupby("atype").agg(N=("f1", "size"), F1_pipelineA=("f1_A", "mean"), F1_pipelineB=("f1", "mean"))
    cmp["B − A"] = cmp.F1_pipelineB - cmp.F1_pipelineA
    cmp["share of overall gap"] = (cmp.N / len(nat)) * cmp["B − A"] / (nat.f1.mean() - nat.f1_A.mean())
    display(cmp.round(3))
    print(f"Overall on {len(nat)} shared questions: Pipeline A F1 = {nat.f1_A.mean():.3f} | Pipeline B F1 = {nat.f1.mean():.3f} "
          f"| gap {nat.f1.mean() - nat.f1_A.mean():+.3f}")
    nat["abstain_A"] = nat.predA == "unknown"
    flag_cmp = pd.DataFrame({
        "abstention rate on answerable questions (lower is better)": [nat[nat.atype != "unknown"].abstain_A.mean(), nat[nat.atype != "unknown"].unanswerable_flag.mean()],
        "recall on natural 'unknown' questions": [nat[nat.atype == "unknown"].abstain_A.mean(), nat[nat.atype == "unknown"].unanswerable_flag.mean()]},
        index=["Pipeline A (null head, α-calibrated)", "Pipeline B (\"Unanswerable\")"]).T
    flag_cmp["N"] = [(nat.atype != "unknown").sum(), (nat.atype == "unknown").sum()]
    print("Unanswerable flags on the same natural questions (matched measures):")
    display(flag_cmp.round(3))
else:
    print("Run PartA_Extractive_QA.ipynb first to enable this comparison.")

# %% [markdown]
# ### 9.4 A stronger human reference: four annotators per question
# The official CoQA development file has **three more independent human answers** per question; the Hugging Face copy keeps only one. With four
# references we can (i) score answers with the **official CoQA leave-one-out F1**, (ii) measure the **human agreement ceiling**, (iii) re-check the
# correlations of §9 against this stronger reference, and (iv) see whether the "unknown" labels themselves are agreed on.

# %%
COQA_DEV = Path.home() / ".cache" / "coqa_official" / "coqa-dev-v1.0.json"
if not COQA_DEV.exists():
    COQA_DEV.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve("https://downloads.cs.stanford.edu/nlp/data/coqa/coqa-dev-v1.0.json", COQA_DEV)
official = json.load(open(COQA_DEV, encoding="utf-8"))["data"]
assert [o["story"] for o in official] == list(load_dataset("stanfordnlp/coqa", split="validation")["story"])
extra = {(sid, t + 1): [o["additional_answers"][k][t]["input_text"] for k in sorted(o["additional_answers"])]
         for sid, o in enumerate(official) for t in range(len(o["questions"]))}
eval_df["refs"] = [["unknown"] if sp == "adversarial" else [a] + extra[(s_, t)]
                   for sp, a, s_, t in zip(eval_df.split, eval_df.answer, eval_df.story_id, eval_df.turn)]

def coqa_loo_f1(pred, refs):
    if len(refs) == 1: return token_f1(pred, refs[0])
    return float(np.mean([max(token_f1(pred, refs[j]) for j in range(len(refs)) if j != i) for i in range(len(refs))]))

eval_df["f1_multi"] = [coqa_loo_f1(p, r) for p, r in zip(eval_df.pred, eval_df.refs)]
nat = eval_df[eval_df.split != "adversarial"]
human = np.mean([np.mean([max(token_f1(r[i], r[j]) for j in range(4) if j != i) for i in range(4)]) for r in nat.refs])
print(f"Natural questions (N={len(nat)}): Pipeline B F1 = {nat.f1.mean():.3f} (single reference) | "
      f"{nat.f1_multi.mean():.3f} (official 4-reference protocol) | human agreement ceiling = {human:.3f}")

ans_items = eval_df[(eval_df.split == "answerable") & eval_df.answered].copy()
rows = []
for m in ["faithfulness", "AR_sim", "AR_judge", "answer_relevance"]:
    g = ans_items[ans_items[m].notna()]
    lo, hi = spearman_ci(g[m], g.f1_multi, g.story_id)
    rows.append(dict(metric=m, N=len(g), spearman_vs_single_ref=spearman(g[m], g.f1),
                     spearman_vs_4_refs=spearman(g[m], g.f1_multi), CI_low=lo, CI_high=hi,
                     kendall_vs_4_refs=kendall_tau_b(g[m], g.f1_multi)))
display(pd.DataFrame(rows).round(3))

unk = eval_df[eval_df.split == "natural-unknown"].copy()
unk["others_answering"] = unk.refs.map(lambda r: sum(answer_type(x) != "unknown" for x in r[1:]))
unk["label"] = np.where(unk.others_answering == 0, "unanimous: all 4 say unknown", "contested: ≥1 other annotator answered")
unk["matches_another_human"] = [(not f) and max([token_f1(g, x) for x in r[1:] if answer_type(x) != "unknown"] or [0]) >= 0.5
                                for g, r, f in zip(unk.generated, unk.refs, unk.unanswerable_flag)]
tab = unk.groupby("label").agg(N=("uid", "size"), system_abstained=("unanswerable_flag", "mean"),
                               answered_and_matches_another_human=("matches_another_human", "sum"))
display(tab.round(3))
print(f"Of the {int((~unk.unanswerable_flag).sum())} natural-unknown questions the system answered, "
      f"{int(unk.matches_another_human.sum())} answers agree (F1 ≥ 0.5) with an answer another human annotator gave.")
ua = unk[~unk.unanswerable_flag]; mh = ua.matches_another_human.astype(bool)
print("Faithfulness of those answers | matches another human: "
      f"{ua[mh].faithfulness.mean():.3f} (N={int(mh.sum())}) | matches no human: {ua[~mh].faithfulness.mean():.3f} (N={int((~mh).sum())})")

# %% [markdown]
# ### 9.5 Statistical uncertainty: story-clustered bootstrap 95 % confidence intervals
# 317 questions is a sample, so every headline number gets a 95 % interval. Whole stories are resampled with replacement (2,000 resamples)
# because questions from one story are correlated, and each adversarial question is its own cluster. Ratio metrics (precision, recall, scores on
# answered questions only) are re-computed inside each resample. The Pipeline A vs B gap uses a **paired** bootstrap on the same questions.

# %%
def cluster_bootstrap(values, clusters, weights=None, B=2000, seed=SEED):
    values = np.asarray(values, float); values = values[:, None] if values.ndim == 1 else values
    weights = np.ones_like(values) if weights is None else np.asarray(weights, float).reshape(values.shape)
    _, inv = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    k = inv.max() + 1
    S = np.zeros((k, values.shape[1])); W = np.zeros_like(S)
    np.add.at(S, inv, values * weights); np.add.at(W, inv, weights)
    draws = np.random.default_rng(seed).integers(0, k, (B, k))
    return S[draws].sum(1) / W[draws].sum(1)          # (B, m) bootstrap estimates

eval_df["cluster"] = np.where(eval_df.split == "adversarial", "adv" + eval_df.uid.astype(str), "s" + eval_df.story_id.astype(str))

def ci_table(df):
    ans_mask = df.answered.values.astype(float); one = np.ones(len(df))
    y_t = (df.atype == "unknown").values.astype(float); y_p = df.unanswerable_flag.values.astype(float)
    cols = {"Faithfulness (all questions)": (df.faithfulness.values, one),
            "Faithfulness (answered only)": (df.faithfulness.values, ans_mask),
            "Answer Relevance (answered)": (np.nan_to_num(df.answer_relevance.values), ans_mask),
            "token-F1 vs gold": (df.f1.values, one),
            "Unanswerable precision": (y_t, y_p), "Unanswerable recall": (y_p, y_t)}
    est = cluster_bootstrap(np.column_stack([v for v, _ in cols.values()]), df.cluster, np.column_stack([w for _, w in cols.values()]))
    point = [np.sum(v * w) / np.sum(w) for v, w in cols.values()]
    t = pd.DataFrame({"estimate": point, "95% CI low": np.nanpercentile(est, 2.5, 0), "95% CI high": np.nanpercentile(est, 97.5, 0)}, index=list(cols))
    f1_boot = 2 * est[:, 4] * est[:, 5] / (est[:, 4] + est[:, 5])
    t.loc["Unanswerable F1"] = [2 * point[4] * point[5] / (point[4] + point[5]), np.nanpercentile(f1_boot, 2.5), np.nanpercentile(f1_boot, 97.5)]
    t["± (half-width)"] = (t["95% CI high"] - t["95% CI low"]) / 2
    return t

ci = pd.concat({"natural CoQA (267, headline)": ci_table(eval_df[eval_df.split != "adversarial"]),
                "all 317 (incl. 50 synthetic)": ci_table(eval_df)})
display(ci.round(3))
ci.round(4).to_csv(OUT / "pipelineB_bootstrap_ci.csv")

if pa_path.exists():
    shared = eval_df[eval_df.split != "adversarial"].copy()
    shared["predA"] = [pa.get((s_, t)) for s_, t in zip(shared.story_id, shared.turn)]
    shared = shared[shared.predA.notna()]
    def paired(mask, label):
        s = shared[mask]
        d = np.array([token_f1(b, g) - token_f1(a, g) for a, b, g in zip(s.predA, s.pred, s.answer)])
        dest = cluster_bootstrap(d, s.cluster)[:, 0]
        return dict(comparison=label, N=len(s), **{"B − A": d.mean(), "95% CI low": np.percentile(dest, 2.5), "95% CI high": np.percentile(dest, 97.5)})
    ab = [paired(np.ones(len(shared), bool), "token-F1, all shared questions"),
          paired((shared.atype == "span").values, "token-F1, span questions only")]
    for lab, m in [("abstention rate on answerable questions", shared.atype != "unknown"),
                   ("recall on natural 'unknown' questions", shared.atype == "unknown")]:
        s = shared[m.values]
        d = s.unanswerable_flag.astype(float).values - (s.predA == "unknown").astype(float).values
        dest = cluster_bootstrap(d, s.cluster)[:, 0]
        ab.append(dict(comparison=lab, N=len(s), **{"B − A": d.mean(), "95% CI low": np.percentile(dest, 2.5), "95% CI high": np.percentile(dest, 97.5)}))
    print("Paired differences, Pipeline B − Pipeline A, on the same questions:")
    display(pd.DataFrame(ab).set_index("comparison").round(3))

# %% [markdown]
# ### 9.6 Custom test cases (hand-written passage, not from CoQA)
# This is a live conversation. Each question sees the system's own previous answers as history. The passage matches the one in Part A, so the two pipelines can be compared directly.

# %%
CUSTOM_PASSAGE = ("The Riverside Public Library opened in 1932 in a small brick building on Mill Street. It was founded by "
    "Margaret Okafor, a retired schoolteacher who donated 600 books from her own collection. In 1975 the library moved to a "
    "larger building next to the town hall, and today it holds more than 80,000 books. The library is open from Monday to "
    "Saturday, and every Thursday evening it hosts a free chess club for teenagers.")
CUSTOM_QS = ["When did the Riverside Public Library open?", "Who founded it?", "How many books did she donate?",
             "Where did the library move in 1975?", "Is the library open on Sundays?",
             "How much does the chess club cost?", "What is the name of the head librarian today?",
             "Who won the chess tournament in 2019?"]
story_chunks["custom"] = chunk_story(CUSTOM_PASSAGE)
hist, crow = [], []
for q in CUSTOM_QS:
    r = pd.Series(dict(story_id="custom", question=q, history=list(hist)))
    r["context"] = "\n".join(f"[{i+1}] {c['text']}" for i, c in enumerate(retrieve(r)))
    a = chat(GEN_MODEL, GEN_SYSTEM, gen_prompt(r), num_predict=64)
    crow.append(dict(question=q, history=list(hist), context=r.context, generated=a, unanswerable_flag=is_unanswerable(a),
                     faithfulness=faithfulness(r.context, q, a)[0]))
    hist.append((q, a))
custom_df = answer_relevance(pd.DataFrame(crow))
print("PASSAGE:", CUSTOM_PASSAGE)
for r in custom_df.itertuples():
    print("-" * 110)
    print("RETRIEVED CONTEXT:", r.context.replace("\n", " | ")[:400])
    print("QUESTION :", r.question)
    print("GENERATED:", r.generated, "   <-- UNANSWERABLE FLAG" if r.unanswerable_flag else "")
    print(f"JUDGE    : faithfulness={r.faithfulness:.2f} | answer relevance="
          f"{'n/a (abstained)' if r.unanswerable_flag else f'{r.answer_relevance:.3f}'}")

# %% [markdown]
# ### 9.7 How much do the results depend on gold history? (gold vs own vs no history)
# The main run follows the official CoQA protocol, where the previous turns shown to the system are the *gold* questions and answers. In a real
# conversation the system only has its own earlier answers, and its mistakes can carry forward. Generation is re-run on the 267 natural questions
# under two more conditions and scored against the gold answers (reference scores only, no judge calls):
# * **own history**: each story's conversation is replayed from turn 1, and every turn's retrieval query and prompt use the system's *own* earlier answers;
# * **no history**: retrieval and prompt see only the current question. This is the same input Pipeline A gets (H = 0), so it is the like-for-like comparison.

# %%
def run_turn(story_id, question, history):
    r = pd.Series(dict(story_id=story_id, question=question, history=list(history)))
    r["context"] = "\n".join(f"[{i+1}] {c['text']}" for i, c in enumerate(retrieve(r)))
    return chat(GEN_MODEL, GEN_SYSTEM, gen_prompt(r), num_predict=64)

nat_q = eval_df[eval_df.split != "adversarial"].copy()
own = {}
for sid, tmax in nat_q.groupby("story_id").turn.max().items():           # replay each story with the system's own answers
    hist = []
    for r in val[(val.story_id == sid) & (val.turn <= tmax)].sort_values("turn").itertuples():
        a = run_turn(sid, r.question, hist); own[(sid, r.turn)] = a; hist.append((r.question, a))
nat_q["gen_own"] = [own[(s_, t)] for s_, t in zip(nat_q.story_id, nat_q.turn)]
nat_q["gen_none"] = [run_turn(s_, q, []) for s_, q in zip(nat_q.story_id, nat_q.question)]
print(f"own-history replay: {len(own)} generated turns over {nat_q.story_id.nunique()} stories; no-history run: {len(nat_q)} questions")

conds = {"Pipeline B, gold history (main run)": nat_q.generated, "Pipeline B, own history": nat_q.gen_own,
         "Pipeline B, no history (same input as A)": nat_q.gen_none}
if pa_path.exists():
    conds["Pipeline A (H = 0)"] = pd.Series([pa.get((s_, t), "") for s_, t in zip(nat_q.story_id, nat_q.turn)], index=nat_q.index)
hist_rows, f1s = [], {}
for name, g in conds.items():
    flag = g.map(lambda x: is_unanswerable(x) or normalize_answer(x) == "unknown")
    f1 = np.array([token_f1("unknown" if fl else p, a) for p, fl, a in zip(g, flag, nat_q.answer)]); f1s[name] = f1
    row = {"condition": name, "F1 all": f1.mean()}
    for t in ["span", "yes/no", "unknown"]:
        row[f"F1 {t}"] = f1[(nat_q.atype == t).values].mean()
    row["abstention on answerable"] = flag[(nat_q.atype != "unknown").values].mean()
    row["recall on unknown"] = flag[(nat_q.atype == "unknown").values].mean()
    hist_rows.append(row)
display(pd.DataFrame(hist_rows).set_index("condition").round(3))
print("Turns after the first only (where history can matter): "
      + " | ".join(f"{n.split(', ')[-1]}: {f1s[n][(nat_q.turn > 1).values].mean():.3f}" for n in conds))

nat_q["cluster"] = "s" + nat_q.story_id.astype(str)
pairs = [("Pipeline B, own history", "Pipeline B, gold history (main run)", None, "own − gold history, all"),
         ("Pipeline B, no history (same input as A)", "Pipeline B, gold history (main run)", None, "no − gold history, all")]
if pa_path.exists():
    pairs += [("Pipeline B, no history (same input as A)", "Pipeline A (H = 0)", None, "B (no history) − A, all"),
              ("Pipeline B, no history (same input as A)", "Pipeline A (H = 0)", "span", "B (no history) − A, span only"),
              ("Pipeline B, no history (same input as A)", "Pipeline A (H = 0)", "not yes/no", "B (no history) − A, excluding yes/no")]
prow = []
for a_, b_, sub, label in pairs:
    m = np.ones(len(nat_q), bool) if sub is None else ((nat_q.atype == "span") if sub == "span" else (nat_q.atype != "yes/no")).values
    d = f1s[a_][m] - f1s[b_][m]; dest = cluster_bootstrap(d, nat_q.cluster[m])[:, 0]
    prow.append({"difference in token-F1": label, "N": int(m.sum()), "estimate": d.mean(),
                 "95% CI low": np.percentile(dest, 2.5), "95% CI high": np.percentile(dest, 97.5)})
display(pd.DataFrame(prow).set_index("difference in token-F1").round(3))

# %% [markdown]
# ## 10. Written analysis
#
# ### 10.1 Final scores
# The headline is the **natural CoQA set (267 questions)**. The 50 synthetic questions mostly score by abstaining (token-F1 0.940), so they would inflate
# every average; they are reported on their own row. 95 % intervals are story-clustered bootstrap intervals (§9.5).
#
# | Set | N | answered | **Faithfulness** (all / answered only) | **Answer Relevance** (answered) | token-F1 vs gold |
# |---|---|---|---|---|---|
# | **Natural CoQA (headline)** | 267 | 217 | **0.835** (0.788–0.879) / 0.825 | **0.793** (0.769–0.815) | **0.568** (0.512–0.629) |
# | answerable (40 per domain) | 200 | 181 | 0.898 / 0.898 | 0.787 | 0.604 |
# | natural *unknown* | 67 | 36 | 0.649 / 0.458 | 0.826 | 0.463 |
# | adversarial (synthetic) | 50 | 3 | 0.893 / 0.889 | 0.603 | 0.940 |
# | all 317, for reference | 317 | 220 | 0.844 / 0.826 | 0.791 | 0.627 |
#
# * **The "Unanswerable" flag.** On natural questions, precision is 0.620, recall 0.463 and F1 **0.530** (95 % CI 0.417–0.634). With the synthetic items
#   included it rises to 0.804 / 0.667 / 0.729, but only because those 50 items are easy abstentions. A label audit (§3.2) confirms that 49 of the 50 are
#   really unanswerable in their foreign story, and the model abstained on 94 % of them. It wrongly abstained on 9.5 % of answerable questions.
# * **Retrieval drives the false abstentions.** Context recall, the share of gold rationales at least half covered by the top 3 chunks, is 0.847. When the
#   rationale *was* retrieved, the model said "Unanswerable" 4.7 % of the time; when it was *not*, 35.5 %. **This also limits what abstention faithfulness
#   means.** Faithfulness is judged against the retrieved chunks, so an abstention after a retrieval miss counts as faithful: on the 19 false abstentions it is
#   0.895. Re-judged against the **full story** (§5.1) it falls to 0.632. The generator behaved sensibly given what it saw; the retriever is the lever.
#   For this reason the table also gives faithfulness on answered questions only (0.825), which does not depend on abstentions.
# * **Pipeline B against Pipeline A on the same 267 questions (§9.3, §9.7).** B scores F1 0.568 against 0.403 (gap +0.166, 95 % CI +0.098 to +0.232).
#   **This is not mainly a difference in answer quality.** 68 % of the gap comes from yes/no questions, which A cannot answer by construction (0.789 vs 0.000),
#   23 % from *unknown* questions and only 10 % from span questions, where the difference (+0.026, CI −0.052 to +0.100) is not significant. Giving both
#   systems the same input (no history) does not change this: B − A is +0.143 overall (CI +0.079 to +0.210), −0.035 on span questions (CI −0.103 to +0.029)
#   and +0.036 without yes/no questions (CI −0.024 to +0.095). On extractable answers, a SQuAD-trained span reader and an 8B generator are statistically tied.
# * **The flags compared on matched measures (§9.3).** Precision cannot be compared across the two parts, because it depends on how many unanswerable
#   questions a set contains. On the same natural questions, the abstention rate on answerable questions is similar (A 0.120, B 0.095; difference −0.025,
#   CI −0.085 to +0.030). B finds more of the natural *unknown* questions (recall 0.463 vs 0.313; +0.149, CI +0.015 to +0.279), a real but modest gain
#   measured on only 67 questions.
# * **Gold history is not inflating the scores (§9.7).** The main run follows the official CoQA protocol and shows the *gold* previous turns. Replaying every
#   conversation with the system's **own** earlier answers (2,065 generated turns) changes F1 by −0.012 (CI −0.054 to +0.029), and removing history
#   altogether by −0.022 (CI −0.073 to +0.029). Errors carry forward very little at a 2-turn window.
# * **Most "missed" unanswerables are contested labels (§9.4).** For 54 of the 67 natural-unknown questions, at least one of the other three annotators *did*
#   give an answer. When all four agree that a question is unanswerable, the system abstains on 11 of 13 (85 %). Of the 36 natural-unknown questions it
#   answered, 21 match an answer another human gave. Recall on the *unknown* class is therefore partly limited by the labels, not only by the flag.
# * **Against all four human answers** (official CoQA protocol, §9.4), Pipeline B scores 0.703 F1 on the 267 natural questions, against a human
#   agreement ceiling of 0.848.
# * **Low faithfulness on answered "unknown" questions is not evidence of hallucination.** Those 36 answers score 0.458, against 0.898 on answerable
#   questions. But the 21 that match another annotator's answer score 0.452 and the 15 that match no annotator score 0.467: the judge rates both groups
#   the same. Many of these answers are plausible readings of a contested question. The low score reflects strict entailment against three short chunks,
#   so it should not be read as a hallucination rate without checking the items by hand.
#
# ### 10.2 Do the metrics penalise the failures they should? (stress test, 25 items × 5 variants)
# | Variant | Faithfulness | AR_sim | AR_judge | penalty | **AR** | Verdict |
# |---|---|---|---|---|---|---|
# | original | 0.94 | 0.489 | 0.92 | 0.00 | **0.704** | reference |
# | off-topic (fluent, grounded, misses the question) | 0.14 | 0.419 | 0.10 | 0.02 | **0.250** | ✔ AR drops in 92 % of items |
# | circular (restates the question) | 0.30 | **0.757** | 0.03 | 0.14 | **0.334** | ✔ composite drops; ✘ AR_sim alone is *fooled* |
# | redundant (correct, padded with repetition) | 0.94 | 0.408 | 0.54 | 0.16 | **0.400** | ✔ AR drops in 100 % of items, faithfulness unchanged |
# | hallucinated (answer from another story) | **0.02** | 0.420 | 0.09 | 0.00 | 0.255 | ✔ faithfulness collapses |
#
# The stress set uses span answers only, so the Yes/No rule of §6 does not affect it. With 25 items per variant, these are directional results.
#
# **Findings:**
# 1. **Reverse-question similarity (the RAGAS answer-relevancy method) can be gamed by circular answers.** An answer that restates the question makes the judge
#    regenerate the question almost verbatim, so AR_sim *rises* to 0.757, above the correct answer's 0.489. This is the circular phrasing the task asks us to penalise, and
#    the embedding metric alone rewards it. The rubric judge (0.03) and the deterministic penalty pull the composite down to 0.334. **An embedding-only
#    relevance metric should never be used without a judge or non-commitment check.**
# 2. **Redundancy is penalised by the right dimension.** Padding leaves faithfulness unchanged (0.94; the padded content is still grounded) and cuts AR from 0.704 to
#    0.400. Both the rubric (0.92 → 0.54) and the penalty contribute, so the two dimensions are orthogonal here, as designed.
# 3. **Faithfulness is not independent of the question.** Off-topic answers are grounded strings, yet faithfulness drops to 0.14. The judge makes short answers
#    self-contained *with the question*, so "*During the Tang dynasty*" becomes a claim about what the question asked, and that claim is unsupported. Without the
#    question a bare phrase cannot be checked at all; with it, some relevance leaks into faithfulness. The score is therefore **answer-to-question
#    groundedness** ("*is this answer to this question supported by the context?*"), a stricter reading than "*is every string in the answer in the context?*".
#
# ### 10.3 Agreement with a human reference, and why it is weak
# No human rated these answers for faithfulness or relevance, so this section uses a **proxy**: token-F1 against the answers CoQA's annotators wrote, i.e.
# human *correctness*. On the 181 answered answerable questions, Spearman ρ is **0.137** for faithfulness (95 % CI −0.025 to 0.294), 0.090 for AR_judge,
# **−0.161 for AR_sim** (CI −0.319 to 0.011, N = 142 without bare Yes/No answers) and **0.073 for the composite AR** (CI −0.072 to 0.226). None of these is
# clearly different from zero. Against all four annotators the picture is the same (faithfulness 0.127, AR 0.082), so a single noisy reference is not the cause.
#
# **A bias of reverse-question similarity on Yes/No answers.** Applying the plain non-committal rule, 16 of the 17 flagged answers are bare "Yes"/"No"
# replies and get AR_sim = 0, so a correct "*No*" to "*Is the library open on Sundays?*" scores only 0.50, and the composite AR correlates at ρ = −0.172
# (AR_sim −0.240). Treating AR_sim as undefined for bare Yes/No answers (§6) scores that example 1.00 and gives ρ = +0.073. The remaining reasons the
# correlations are weak:
# 1. **They measure different things.** Faithfulness asks "*is it supported by what was retrieved?*" and relevance asks "*does it address the question?*".
#    Neither asks "*is it the right answer?*". §9.1 lists answers that are fully faithful and relevant but wrong. For example, "*Mostafa Ahmadi Roshan*" against gold
#    "*Reza Qashqaei*": both names are in the retrieved chunk, and the model resolved "*his*" to the wrong person. **Grounded is not the same as correct.** Mean AR is
#    0.793 for correct answers and 0.773 for wrong ones, which is what a relevance metric should do: a wrong name is still a relevant answer to a *who* question.
# 2. **AR_sim still has a length bias.** Even without Yes/No answers its correlation is negative. A minimal correct answer ("*Bob's wife*") under-determines the
#    question, so the reverse questions drift and similarity falls; longer answers yield more specific reverse questions.
# 3. **Ceiling effects.** 70 % of answers are correct and faithfulness is 1.0 for most of them. Heavy ties limit any rank correlation.
# 4. **The proxy is noisy too.** Token-F1 gives "*Buy Miriam*" against "*win Miriam*" only 0.5 and scores correct paraphrases as 0.
#
# **Judge failure modes** (§9.1–9.2).
# * **Yes/no answers.** Seven correct yes/no answers score 0 under at least one prompt. In the §5 trace the judge's reasoning quotes the context that supports the
#   claim and still returns NOT_SUPPORTED, a verdict that contradicts its own reasoning. A polarity-aware prompt did not help: mean faithfulness moved from 0.818 to
#   0.788 (−0.030, 95 % CI −0.121 to +0.061; 1 item up, 2 down, 30 unchanged). The test is **inconclusive** on 33 items, and the item list shows why: the new
#   prompt fixed one case ("*Did she kill someone? Yes*") but *introduced* a polarity flip in another ("*Does he admit to doing evil acts? No*" became
#   "*Tony Alamo admitted to doing evil acts*"). The remaining cases are **strict entailment** where annotators used **pragmatic inference** ("*has photos of
#   models on her walls*" → "*looks at photographs often*"), facts stated in a character's thoughts, or truncated context.
# * **Rubric judge leaking correctness.** Although told not to judge correctness, the rubric gave "*Bob's wife*" (gold: *Bob's wife*) a score of 1 because it decided
#   from the conversation history that the answer was "factually incorrect". It also misread "*a Spanish peasant in correct costume*" as describing *she*.
# * We reduced self-preference bias by using a different judge model, and positional variance by using temperature 0. Verbosity leniency remains: the rubric
#   still gives padded answers 0.54, which is why the deterministic penalty is needed.
#
# **Recommendation.** Report three numbers for a RAG system: faithfulness, answer relevance, *and* a reference-based correctness score, on natural data, with
# intervals. Check abstentions against the full document as well as the retrieved context. Calibrate the judge on a small human-labelled sample before
# trusting it, and keep a rubric or non-commitment check next to any embedding-based relevance score, with a rule for answers (such as bare Yes/No) where
# reverse-question similarity is undefined.


# %%
keep = ["uid", "split", "source", "story_id", "turn", "question", "answer", "context", "generated", "unanswerable_flag",
        "f1", "rationale_cov", "faithfulness", "abstention_vs_story", "AR_sim", "AR_judge", "penalty", "answer_relevance"]
eval_df[keep].to_csv(OUT / "pipelineB_results.csv", index=False)
stress_df[["uid", "variant", "question", "generated", "faithfulness", "AR_sim", "AR_judge", "penalty", "answer_relevance"]].to_csv(OUT / "metric_stress_test.csv", index=False)
with open(OUT / "judge_traces.jsonl", "w", encoding="utf-8") as f:
    for r in pd.concat([eval_df, stress_df]).itertuples():
        f.write(json.dumps(dict(uid=str(r.uid), question=r.question, answer=r.generated, faithfulness_judge=r.faith_judge,
                                reverse_questions=r.revq, relevance_rubric=r.rubric), ensure_ascii=False, default=str) + "\n")
for p in sorted(OUT.iterdir()): print("  ", p.name)

# %% [markdown]
# ## Remote Lab evidence (BITS CSIS Virtual Lab – Prayogshala)
#
# Pipeline B needs a local LLM server (Ollama) and a GPU for the 8–9B generator and judge. In the BITS CSIS Virtual Lab (Prayogshala) neither was available (C9), so, as the assignment instructions allow, Pipeline B was run on the local GPU machine described at the top of this notebook. Pipeline A was run end to end in the lab; its screenshots (C1–C8) are in the evidence section of the Part A notebook and in `screenshots/`.
#
# **C9 – Lab terminal: `nvidia-smi` cannot reach an NVIDIA driver and `ollama` is not installed, so Pipeline B could not run in the lab.**
#
# ![C9_virtual_lab_partB_issue_no_gpu_no_ollama](screenshots/C9_virtual_lab_partB_issue_no_gpu_no_ollama.png)
#
# ### Local PC evidence (platform used for Pipeline B)
#
# **D1 – This notebook open on the local PC, with the cell output `Ollama version: 0.40.6` and the three local models. The terminal shows `nvidia-smi` (NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB, with Ollama's `llama-server.exe` on the GPU), `ollama list` (`qwen3.5:9b`, `bge-m3`, `qwen3:8b`) and `ollama ps` (`qwen3:8b` loaded at 100 % GPU).**
#
# ![D1_local_pc_partB_gpu_ollama](screenshots/D1_local_pc_partB_gpu_ollama.png)
