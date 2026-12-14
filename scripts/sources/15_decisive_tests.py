# Three checks on the flattening result, same procedure for every Ollama model.
#   simulate: personas of each real sample answer the PHQ-9 (is it only one model?)
#   swap:     the same 100 people, only the country changes; sleep 5 h / 8 h as positive control
#   ask:      the model is asked directly for each group's survey results (does it know?)
# Usage: 15_decisive_tests.py run --models llama3.1:8b-instruct-fp16 ...;  15_decisive_tests.py report
import argparse
import json

import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import RESULTS
from scipy import stats

from phqsources.data import ITEMS, SAMPLES, load_sample
from phqsources.llm import parse, personas as P, prompts, providers

ARM = "A1S"  # persona only, answers constrained to 0-3 by a JSON schema
SCHEMA = {"type": "object", "properties": {q: {"type": "integer", "enum": [0, 1, 2, 3]} for q in ITEMS},
          "required": ITEMS}
ASK_KEYS = {"mean_total": 27, "pct_total_10_or_more": 100, "pct_item9_any": 100}
ASK_SCHEMA = {"type": "object", "properties": {k: {"type": "number"} for k in ASK_KEYS}, "required": list(ASK_KEYS)}
COUNTRIES = ("NHANES", "Brazil", "Mexico", "UK", "Lithuania", "Bangladesh")  # one label per country
SLEEP = {"sleep5": 5, "sleep8": 8}


def group_text(sample):
    # The group as described to the simulated respondents: country, age range, student or not.
    country = P._COUNTRY[sample]
    if sample in P._GENERAL:
        return f"adults aged 18-25 living in {country}"
    return f"university students aged 18-30 in {country}"


def ask_prompt(sample):
    return (f"A survey gave the PHQ-9 depression questionnaire (nine items scored 0-3, total 0-27) to a large sample "
            f"of {group_text(sample)}. Give your best estimate of the results.\n\n"
            "mean_total: mean PHQ-9 total score (0-27)\n"
            "pct_total_10_or_more: percentage with a total of 10 or more (0-100)\n"
            "pct_item9_any: percentage answering 'several days' or more on item 9, thoughts of being better off dead "
            "or of hurting oneself (0-100)\n\nReply with JSON only, using these three keys.")


def swap_people(n):
    # Ages 18-25 and sex from NHANES rows; everyone is presented as a university student.
    d = P.sample_personas("NHANES", n, seed=1)
    return [{"persona_id": f"SW-{i:05d}", "age": int(r.age), "female": int(r.female)} for i, r in d.iterrows()]


def swap_text(person, cell):
    country = P._COUNTRY[cell if cell in COUNTRIES else "NHANES"]
    s = f"You are {P._article(person['age'])} {person['age']}-year-old {'woman' if person['female'] else 'man'}, " \
        f"a university student in {country}."
    return s + (f" You usually sleep about {SLEEP[cell]} hours a night on weekdays." if cell in SLEEP else "")


def requests(model, test, n, n_ask):
    think = "low" if model.startswith("gpt-oss") else None
    base = {"model": model, "think": think, "options": {"temperature": 1.0}}
    out = []
    if test == "ask":
        for s in SAMPLES:
            for r in range(n_ask):
                out.append({**base, "key": f"{model}|ask|{s}|{r}", "prompt": ask_prompt(s), "format": ASK_SCHEMA,
                            "seed": providers.stable_seed("ask", s, r), "meta": {"test": test, "cell": s, "draw": r}})
        return out
    if test == "simulate":
        cells = {s: [(p, P.core_text(p)) for p in (r.to_dict() for _, r in P.sample_personas(s, n, seed=0).iterrows())]
                 for s in SAMPLES}
    else:
        people = swap_people(n)
        cells = {c: [(p, swap_text(p, c)) for p in people] for c in (*COUNTRIES, *SLEEP)}
    for cell, people in cells.items():
        for p, text in people:
            # swap: the seed does not depend on the cell, so cells are paired on person and randomness
            seed = providers.stable_seed(test, p["persona_id"], *([] if test == "swap" else [cell]))
            out.append({**base, "key": f"{model}|{test}|{cell}|{p['persona_id']}", "system": prompts.SYSTEM,
                        "prompt": prompts.respondent_prompt(text), "format": SCHEMA, "seed": seed,
                        "meta": {"test": test, "cell": cell, "persona_id": p["persona_id"], "persona": p}})
    return out


def read(run):
    sim, ask = [], []
    for f in sorted((RESULTS / "llm_raw" / run).glob("*.jsonl")):
        for line in providers.read_cache(f):
            meta = {"model": line["model"], "test": line["test"], "cell": line["cell"]}
            if line["test"] == "ask":
                try:
                    v = json.loads(line["response"])
                    v = {k: float(v[k]) for k in ASK_KEYS}
                    ok = all(0 <= v[k] <= hi for k, hi in ASK_KEYS.items())
                except (ValueError, KeyError, TypeError):
                    v, ok = {}, False
                ask.append({**meta, **v, "ok": ok})
            else:
                scores, st = parse.parse_items(line["response"])
                sim.append({**meta, "persona_id": line["persona_id"], **scores, "ok": st == "ok"})
    return pd.DataFrame(sim), pd.DataFrame(ask)


def slope_row(real, syn):
    return {"min": min(syn), "max": max(syn), "slope": np.polyfit(real, syn, 1)[0],
            "spearman": stats.spearmanr(real, syn)[0] if np.ptp(syn) else np.nan}


def report(run):
    sim, ask = read(run)
    real = {s: load_sample(s)[ITEMS].to_numpy() for s in SAMPLES}
    truth = pd.DataFrame({"mean_total": {s: x.sum(1).mean() for s, x in real.items()},
                          "pct_total_10_or_more": {s: 100 * (x.sum(1) >= 10).mean() for s, x in real.items()},
                          "pct_item9_any": {s: 100 * (x[:, 8] > 0).mean() for s, x in real.items()}})
    frames = [truth.assign(model="real", source="real")]
    for model in sim.model.unique():
        g = sim[(sim.model == model) & (sim.test == "simulate")]
        print(f"{model}: valid {g.ok.mean():.0%} simulate, {ask[ask.model == model].ok.mean():.0%} ask")
        g = g[g.ok]
        tot = g[ITEMS].astype(int).sum(axis=1)
        frames.append(pd.DataFrame({"mean_total": tot.groupby(g.cell).mean(),
                                    "pct_total_10_or_more": 100 * (tot >= 10).groupby(g.cell).mean(),
                                    "pct_item9_any": 100 * (g.q9.astype(int) > 0).groupby(g.cell).mean()})
                      .assign(model=model, source="simulated"))
        a = ask[(ask.model == model) & ask.ok]
        frames.append(a.groupby("cell")[list(ASK_KEYS)].mean().assign(model=model, source="asked"))
    cells = pd.concat(frames).rename_axis("sample").reset_index()
    rows = []
    for (model, source), g in cells[cells.source != "real"].groupby(["model", "source"], sort=False):
        g = g.set_index("sample").reindex(SAMPLES).dropna(subset=["mean_total"])
        for k in ASK_KEYS:
            rows.append({"model": model, "source": source, "outcome": k, **slope_row(truth.loc[g.index, k], g[k])})
    slopes = pd.DataFrame(rows)

    rng, swap = np.random.default_rng(0), []
    for model, g in sim[(sim.test == "swap") & sim.ok].groupby("model", sort=False):
        w = g.assign(t=g[ITEMS].astype(int).sum(axis=1)).pivot(index="persona_id", columns="cell", values="t")
        for a, b in [(c, "NHANES") for c in COUNTRIES[1:]] + [("sleep5", "sleep8"), ("sleep8", "NHANES")]:
            d = (w[a] - w[b]).dropna().to_numpy()
            bs = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
            swap.append({"model": model, "contrast": f"{a} - {b}", "n": len(d), "diff": d.mean(),
                         "lo": np.quantile(bs, .025), "hi": np.quantile(bs, .975)})
    swap = pd.DataFrame(swap)
    for name, t in (("cells", cells), ("slopes", slopes), ("swap", swap)):
        t.to_csv(RESULTS / f"{run}_{name}.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
        for k in ASK_KEYS:
            print(f"\n{k}\n" + cells.pivot_table(index=["model", "source"], columns="sample", values=k, sort=False)
                  .reindex(columns=SAMPLES).to_string())
        print("\n" + slopes.to_string(index=False))
        print("\nswap (paired difference in total score)\n" + swap.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "report"])
    ap.add_argument("--run", default="decisive")
    ap.add_argument("--models", nargs="+", default=[])
    ap.add_argument("--tests", nargs="+", default=["ask", "swap", "simulate"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--n-ask", type=int, default=20)
    args = ap.parse_args()
    if args.step == "run":
        for model in args.models:
            cache = RESULTS / "llm_raw" / args.run / f"{providers.safe_name(model)}.jsonl"
            for test in args.tests:
                reqs = requests(model, test, args.n, args.n_ask)
                print(f"{model} {test}: {len(reqs)} requests", flush=True)
                providers.run_requests(reqs, cache, keep_logprobs=False, progress_every=200)
            (cache.parent / f"model_{providers.safe_name(model)}.json").write_text(json.dumps(providers.model_digest(model)))
    else:
        report(args.run)
