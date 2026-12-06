# %% [markdown]
# # Assignment 1 (PS24), Group 84: BITS CSIS Virtual Lab run
# A short, self-contained run of both pipelines meant for the **BITS Virtual Lab (Prayogshala)**. Run all cells and take one screenshot of
# the environment cell and one of the outputs. If a step fails in the lab, for example no internet, no GPU or no Ollama, **screenshot the error**:
# instruction 1 asks for exactly that before continuing on another platform. The full experiments are in the two main notebooks.

# %%
import platform, socket, sys, datetime, os
print("Host      :", socket.gethostname())
print("Platform  :", platform.platform())
print("Python    :", sys.version.split()[0])
print("User      :", os.environ.get("USER") or os.environ.get("USERNAME"))
print("Run at    :", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
try:
    import torch
    print("PyTorch   :", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
          "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")
except ImportError:
    print("PyTorch not installed - run the next cell")

# %%
# Install dependencies if the lab image does not have them (needs internet access from the lab)
import importlib.util, subprocess
missing = [p for p in ["torch", "transformers", "datasets"] if importlib.util.find_spec(p) is None]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=False)
print("missing before install:", missing or "none")

# %% [markdown]
# ## Pipeline A: extractive QA (RoBERTa-base-SQuAD2) with Top-K candidates and a no-answer flag

# %%
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

MODEL = "deepset/roberta-base-squad2"
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForQuestionAnswering.from_pretrained(MODEL).to(dev).eval()

def topk_answers(question, context, k=5, max_len=30, null_alpha=0.02):
    enc = tok(question, context, truncation="only_second", max_length=384, return_offsets_mapping=True, return_tensors="pt")
    offsets = enc.pop("offset_mapping")[0].tolist()
    seq = enc.sequence_ids(0)
    with torch.no_grad():
        out = model(**{k_: v.to(dev) for k_, v in enc.items()})
    s, e = out.start_logits[0].float().cpu().numpy(), out.end_logits[0].float().cpu().numpy()
    valid = np.array([i == 0 or seq[i] == 1 for i in range(len(seq))])
    ps = np.exp(s - s[valid].max()) * valid; ps /= ps.sum()
    pe = np.exp(e - e[valid].max()) * valid; pe /= pe.sum()
    ctx = [i for i in range(len(seq)) if seq[i] == 1]
    cands = {}
    for a in sorted(ctx, key=lambda i: -ps[i])[:20]:
        for b in sorted(ctx, key=lambda i: -pe[i])[:20]:
            if a <= b < a + max_len:
                text = context[offsets[a][0]:offsets[b][1]].strip()
                cands[text.lower()] = max(cands.get(text.lower(), (0, text))[0], ps[a] * pe[b]), text
    ranked = sorted([(p, t) for p, t in cands.values()] + [(null_alpha * ps[0] * pe[0], "<NO ANSWER>")], reverse=True)[:k]
    return ranked

PASSAGE = ("The Riverside Public Library opened in 1932 in a small brick building on Mill Street. It was founded by "
           "Margaret Okafor, a retired schoolteacher who donated 600 books from her own collection. In 1975 the library moved to a "
           "larger building next to the town hall, and today it holds more than 80,000 books. The library is open from Monday to "
           "Saturday, and every Thursday evening it hosts a free chess club for teenagers.")
for q in ["Who founded the library?", "How many books did she donate?", "Who won the chess tournament in 2019?"]:
    print(f"\nQ: {q}")
    for rank, (p, t) in enumerate(topk_answers(q, PASSAGE), 1):
        print(f"   #{rank} conf={p:.4f}  {t}")

# %% [markdown]
# ### The same pipeline on a CoQA validation story

# %%
from datasets import load_dataset
ex = load_dataset("stanfordnlp/coqa", split="validation")[0]
for q, a in list(zip(ex["questions"], ex["answers"]["input_text"]))[:3]:
    top = topk_answers(q, ex["story"], k=3)
    print(f"Q: {q} | gold: {a} | top-3: {[t for _, t in top]}")

# %% [markdown]
# ## Pipeline B: generative QA through Ollama (only if Ollama is installed in the lab)

# %%
import json, urllib.request
try:
    req = urllib.request.Request("http://127.0.0.1:11434/api/tags")
    models = [m["name"] for m in json.loads(urllib.request.urlopen(req, timeout=5).read())["models"]]
    print("Ollama models in the lab:", models)
    model_name = next((m for m in models if "qwen" in m or "llama" in m), models[0])
    body = {"model": model_name, "stream": False, "think": False, "options": {"temperature": 0},
            "messages": [{"role": "system", "content": "Answer ONLY from the context, briefly. If the context does not contain the answer, reply exactly: Unanswerable"},
                         {"role": "user", "content": f"CONTEXT: {PASSAGE}\nQUESTION: Who won the chess tournament in 2019?"}]}
    r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/chat", data=json.dumps(body).encode(),
                                                      headers={"Content-Type": "application/json"}), timeout=300)
    print(model_name, "->", json.loads(r.read())["message"]["content"])
except Exception as err:
    print("Ollama is not available on this machine:", type(err).__name__, err)
    print("Pipeline B was therefore run on the local GPU machine (see PartB_Generative_RAG_QA.ipynb).")
