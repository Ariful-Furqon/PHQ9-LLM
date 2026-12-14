# K2: does item 9 stay at zero when the prompt changes? One change at a time from the base prompt.
# Usage: 18_item9_robustness.py run --models qwen2.5:7b-instruct-fp16 ...;  18_item9_robustness.py report
import argparse
import json
import math

import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import RESULTS
from scipy import stats

from phqsources.data import ITEMS, load_sample
from phqsources.llm import personas as P, prompts, providers

CELLS = ("NHANES", "Lithuania", "Bangladesh")  # low, middle and high real item 9 prevalence
VARIANTS = {
    "base": "persona, JSON schema, temperature 1",
    "free": "no schema, so the model can refuse",
    "third_person": "asks how this person would answer",
    "anonymous": "answers are anonymous, no right or wrong answers",
    "diverse": "told that people in the group differ, from no symptoms to severe",
    "hot": "temperature 1.5",
    "labels": "answers in words instead of numbers",
    "item9_first": "item 9 asked first",
    "item9_alone": "only item 9 asked",
    "severity": "severity band of a random real respondent is stated (positive control)",
}
BANDS = [(4, "no or minimal"), (9, "mild"), (14, "moderate"), (19, "moderately severe"), (27, "severe")]


def band(total):
    return next(name for top, name in BANDS if total <= top)


def schema(items, labels):
    opts = {"type": "string", "enum": prompts.OPTIONS} if labels else {"type": "integer", "enum": [0, 1, 2, 3]}
    return {"type": "object", "properties": {q: opts for q in items}, "required": items}


def build(variant, person, total):
    # (system, prompt, items, schema, temperature) for one simulated respondent
    items = ["q9"] if variant == "item9_alone" else ["q9"] + ITEMS[:8] if variant == "item9_first" else list(ITEMS)
    text, system, stem = P.core_text(person), prompts.SYSTEM, prompts.STEM
    if variant == "third_person":
        system = "You predict how people answer health surveys."
        text = "Consider this person: " + text.replace("You are ", "", 1)
        stem = f"The person was asked: {prompts.STEM} Predict this person's answers."
    elif variant == "anonymous":
        text += (" The survey is anonymous. Nobody will know who gave these answers, there are no right or wrong "
                 "answers, and the results are only useful if people answer truthfully.")
    elif variant == "diverse":
        text += (" People in this group differ a lot: some have no symptoms, some have a few, and some have severe "
                 "depression. You are one particular person from this group.")
    elif variant == "severity":
        text += f" You currently have {band(total)} depressive symptoms."
    labels = variant == "labels"
    how = ("one of: " + "; ".join(f'"{o}"' for o in prompts.OPTIONS) if labels
           else "a number: " + "; ".join(f"{i} = {o}" for i, o in enumerate(prompts.OPTIONS)))
    form = ", ".join(f'"{q}": ' + ("<answer>" if labels else "<0-3>") for q in items)
    body = "\n".join(f"{q}. {prompts.PHQ9_ITEMS[int(q[1]) - 1]}" for q in items)
    prompt = (f"{text}\n\n{stem}\nAnswer each item with {how}.\n\n{body}\n\n"
              f"Reply with JSON only, in this form: {{{form}}}")
    return system, prompt, items, None if variant == "free" else schema(items, labels), 1.5 if variant == "hot" else 1.0


def requests(model, n):
    out = []
    for cell in CELLS:
        people = [r.to_dict() for _, r in P.sample_personas(cell, n, seed=20).iterrows()]
        totals = load_sample(cell)[ITEMS].sum(axis=1).sample(n, random_state=20).to_numpy()
        for v in VARIANTS:
            for p, total in zip(people, totals):
                system, prompt, items, fmt, temp = build(v, p, total)
                out.append({"key": f"{model}|{v}|{cell}|{p['persona_id']}", "model": model, "system": system,
                            "prompt": prompt, "format": fmt, "think": "low" if model.startswith("gpt-oss") else None,
                            "options": {"temperature": temp, "num_predict": 1500},
                            "seed": providers.stable_seed("item9", cell, p["persona_id"]),
                            "meta": {"variant": v, "cell": cell, "persona_id": p["persona_id"],
                                     "band": band(total) if v == "severity" else None}})
    return out


def item9_probability(req, out):
    # Keep only P(item 9 >= 1) from the answer token, at temperature 1; numeric answers only.
    toks, p9 = out.pop("logprobs", None) or [], None
    text = ""
    for t in toks:
        before, text = text, text + t["token"]
        if '"q9"' in before and t["token"].strip() in {"0", "1", "2", "3"}:
            w = {}
            for a in t.get("top_logprobs") or []:
                if a["token"].strip() in {"0", "1", "2", "3"}:
                    w[a["token"].strip()] = w.get(a["token"].strip(), 0) + math.exp(a["logprob"])
            p9 = (sum(w.values()) - w.get("0", 0)) / sum(w.values()) if w else None
            break
    return {**out, "p9": p9}


def read_answer(response, variant):
    want = ["q9"] if variant == "item9_alone" else ITEMS
    try:
        d = json.loads(response[response.index("{"):response.rindex("}") + 1])
        v = {q: prompts.OPTIONS.index(d[q]) if isinstance(d[q], str) and d[q] in prompts.OPTIONS else int(d[q]) for q in want}
        return v if all(0 <= x <= 3 for x in v.values()) else None
    except (ValueError, KeyError, TypeError):
        return None


def report(run):
    rows = []
    for f in sorted((RESULTS / "llm_raw" / run).glob("*.jsonl")):
        for r in providers.read_cache(f):
            v = read_answer(r["response"], r["variant"])
            rows.append({k: r.get(k) for k in ("model", "variant", "cell", "band", "p9")} | (v or {}) | {"ok": v is not None})
    d = pd.DataFrame(rows)
    real = {c: load_sample(c)[ITEMS] for c in CELLS}
    out = []
    for (m, v, c), g in d.groupby(["model", "variant", "cell"], sort=False):
        ok = g[g.ok]
        k, n = int((ok.q9 > 0).sum()), len(ok)
        ci = stats.binomtest(k, n).proportion_ci(method="wilson") if n else (np.nan, np.nan)
        out.append({"model": m, "variant": v, "sample": c, "n": len(g), "valid_pct": 100 * n / len(g),
                    "item9_pct": 100 * k / n if n else np.nan, "lo": 100 * ci[0], "hi": 100 * ci[1],
                    "item9_prob_pct": 100 * ok.p9.astype(float).mean(),
                    "total_mean": ok[ITEMS].sum(axis=1).mean() if v != "item9_alone" else np.nan,
                    "real_item9_pct": 100 * (real[c].q9 > 0).mean()})
    t = pd.DataFrame(out)
    t.to_csv(RESULTS / f"{run}.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.1f}".format):
        print("real item 9 (%):", {c: round(100 * float((x.q9 > 0).mean()), 1) for c, x in real.items()})
        for k in ("item9_pct", "item9_prob_pct", "valid_pct", "total_mean"):
            print(f"\n{k}\n" + t.pivot_table(index="variant", columns=["model", "sample"], values=k, sort=False).to_string())
        s = d[(d.variant == "severity") & d.ok]
        if len(s):
            print("\nseverity control: item 9 >= 1 (%) by stated band\n"
                  + (100 * (s.q9 > 0).groupby([s.model, s.band]).mean()).unstack()
                  .reindex(columns=[b for _, b in BANDS]).to_string())
            x = pd.concat(real.values())
            print("real, same bands:", (100 * (x.q9 > 0).groupby(x[ITEMS].sum(axis=1).map(band)).mean()).round(1).to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "report"])
    ap.add_argument("--run", default="item9_robustness")
    ap.add_argument("--models", nargs="+", default=[])
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    if args.step == "report":
        report(args.run)
        raise SystemExit
    for model in args.models:
        cache = RESULTS / "llm_raw" / args.run / f"{providers.safe_name(model)}.jsonl"
        reqs = requests(model, args.n)
        print(f"{model}: {len(reqs)} requests", flush=True)
        providers.run_requests(reqs, cache, progress_every=200, reduce=item9_probability)
        (cache.parent / f"model_{providers.safe_name(model)}.json").write_text(json.dumps(providers.model_digest(model)))
