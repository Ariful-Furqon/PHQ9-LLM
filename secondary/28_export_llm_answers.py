# Write the LLM answers behind the article to llm_answers/, without anything taken from real respondents.
# Left out: prompts (some contain real answer sheets), personas (age and sex of real respondents),
# reasoning texts (they can repeat the prompt), and the severity band of the control prompt.
# Usage: 28_export_llm_answers.py
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "results/llm_raw", ROOT / "llm_answers"
# output file: (folder of the run, pattern of its files)
RUNS = {"study1_persona_direct_country": ("decisive", "*"), "study1_local_respondents": ("local_prompt", "*"), "study1_item9_prompts": ("item9_robustness", "*"),
        "study1_qwen32b": ("pilot_big32b", "*"), "study1_full_sampling": ("pilot_full_sampling", "*"),
        "study1_repair_united_states": ("pilot", "*_forced"), "study1_repair_other_samples": ("transfer", "*_forced"), "study1_repair_weight": ("alpha_select", "*_forced"),
        "study2": ("confirmatory", "*"), "study2_qwen32b": ("big32b", "*"), "study2_qwen7b_4bit": ("quant7b", "*"), "study2_full_sampling": ("full_sampling", "*"),
        "gad7": ("gad7", "*"), "gad7_full_sampling": ("gad7_full_sampling", "*"),
        "study1_equal_information": ("pilot_equal_information", "*"), "study2_equal_information": ("equal_information", "*")}
WORDS = {"Not at all": 0, "Several days": 1, "More than half the days": 2, "Nearly every day": 3}
COLUMNS = ["model", "condition", "sample", "draw", "n_local", "respondent", "seed", "temperature", "top_p", "top_k"]


def row(d):
    opt = d.get("options") or {}
    forced = "decoding" in opt  # drawn from the token probabilities, so there are no sampling limits
    out = {"model": d["model"], "condition": d.get("variant") or d.get("test") or d.get("arm") or "simulate", "sample": d.get("cell") or d.get("population"),
           "draw": d.get("draw"), "n_local": d.get("n_local"), "respondent": d.get("persona_id") or d["key"].split("|")[-1],
           "seed": opt.get("seed", d.get("seed")), "temperature": opt.get("temperature"),
           "top_p": None if forced else opt.get("top_p", 0.9), "top_k": None if forced else opt.get("top_k", 40)}
    try:
        v = json.loads(d["response"])
    except ValueError:
        v = None
    if isinstance(v, dict):
        v = {q: WORDS.get(x, x) if isinstance(x, str) else x for q, x in v.items()}  # one prompt asked for words
    if isinstance(v, dict) and all(isinstance(x, (int, float)) for x in v.values()):
        out |= v
    elif d.get("n_local"):
        out["other_text"] = "[not valid]"  # the prompt held real answer sheets, so the text is not copied
    else:
        out["other_text"] = d["response"]
    if "p9" in d:
        out["p_item9_endorsed"] = d["p9"]
    return out


def main():
    OUT.mkdir(exist_ok=True)
    for name, (folder, pattern) in RUNS.items():
        rows = []
        for f in sorted((RAW / folder).glob(f"{pattern}.jsonl")):
            rows += [row(json.loads(line)) for line in f.open(encoding="utf-8") if line.strip()]
        seen = {c for r in rows for c in r}
        items = sorted(c for c in seen if re.fullmatch(r"q\d", c))
        extra = sorted(seen - set(COLUMNS) - set(items))
        with (OUT / f"{name}.csv").open("w", encoding="utf-8", newline="") as h:
            w = csv.DictWriter(h, COLUMNS + items + extra, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(f"{name}: {len(rows)} rows, items {len(items)}, other columns {extra}")


if __name__ == "__main__":
    main()
