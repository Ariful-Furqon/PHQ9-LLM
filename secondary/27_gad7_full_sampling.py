# The LLM part of the GAD-7 analysis again, with plain sampling (top-p 1, no top-k).
# docs/gad7_plan.md asks for this because full sampling changed a verdict for the PHQ-9 (H3b, gpt-oss).
# Personas, seeds, prompts, donor samples, local samples, and rules are those of 25_gad7.py.
# Usage: 27_gad7_full_sampling.py run;   27_gad7_full_sampling.py analyse
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "secondary")]
gad7 = importlib.import_module("25_gad7")

FULL = {"temperature": 1.0, "top_p": 1.0, "top_k": 0}
MODELS = ["qwen2.5:7b-instruct-fp16", "llama3.1:8b-instruct-fp16", "gpt-oss:20b"]
gad7.CACHE = ROOT / "results/llm_raw/gad7_full_sampling"
gad7.RES = ROOT / "results/gad7_full_sampling"
send = gad7.providers.run_requests
gad7.providers.run_requests = lambda reqs, *a, **k: send([{**r, "options": FULL} for r in reqs], *a, **k)

if __name__ == "__main__":
    gad7.check_committed()
    gad7.run(MODELS) if sys.argv[1] == "run" else gad7.analyse(8)
