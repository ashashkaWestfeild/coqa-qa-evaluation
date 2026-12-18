"""Package the submission as <group>.zip (run from the submission folder):  python src/make_zip.py
The LLM cache is slimmed to chat calls only (embeddings are recomputed by bge-m3 on re-run) to keep the zip small."""
import json, zipfile
from pathlib import Path

GROUP = "84"
ROOT = Path.cwd()
OUT_ZIP = ROOT.parent / f"{GROUP}.zip"
SKIP = {"outputs/partB/llm_cache.jsonl"}

files = ["README.md", "PartA_Extractive_QA.ipynb", "PartB_Generative_RAG_QA.ipynb", "Lab_Run_BITS_Virtual_Lab.ipynb"]
for d in ["reports", "outputs", "screenshots", "src"]:
    files += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / d).rglob("*")) if p.is_file() and "__pycache__" not in p.parts]

with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        if f in SKIP:
            continue
        z.write(f, f"{GROUP}/{f}")
    slim = [l for l in open("outputs/partB/llm_cache.jsonl", encoding="utf-8") if not isinstance(json.loads(l)["value"], list)]
    z.writestr(f"{GROUP}/outputs/partB/llm_cache.jsonl", "".join(slim))
print(f"wrote {OUT_ZIP.resolve()}  ({OUT_ZIP.stat().st_size/1e6:.1f} MB, {len(files)} files, {len(slim)} cached LLM calls)")
for line in [l for l in open("README.md", encoding="utf-8") if "<name>" in l or "<id>" in l or "<add the screenshot" in l][:3]:
    print("REMINDER - placeholder still in README:", line.strip()[:90])
