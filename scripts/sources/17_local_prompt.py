# Fair test of K1: the LLM sees the same n local answer sheets that the local copula is fitted to.
#   sheets: persona + n real answer sheets in the prompt;  repeat: persona only, new people and seeds
# Usage: 17_local_prompt.py run --models qwen2.5:7b-instruct-fp16 ...;  17_local_prompt.py evaluate
# Cached prompts contain real answer sheets: do not redistribute the raw cache.
import argparse
import importlib
import json

import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import RESULTS

from phqsources import distance
from phqsources.baselines import GaussianCopula
from phqsources.data import ITEMS, SAMPLES, load_sample
from phqsources.llm import parse, personas as P, prompts, providers

tests = importlib.import_module("15_decisive_tests")
local = importlib.import_module("16_local_vs_llm")
COUNTRY = importlib.import_module("19_borrow_or_measure").COUNTRY
SHEET_SIZES = [10, 50]


def split(x, draw):
    # Same calibration and evaluation people as 16_local_vs_llm.py for this draw.
    perm = np.random.default_rng(1000 + draw).permutation(len(x))
    return perm, x[perm[max(local.SIZES):]][local.N_SYN:][:800]


def sheets_text(sheets, rng):
    lines = "\n".join(" ".join(map(str, r)) for r in sheets[rng.permutation(len(sheets))])
    return (f"Below are the real answers of {len(sheets)} other people from the same group, one person per line, "
            f"items q1 to q9 in order (0-3). People differ from one another; use these answers to judge how common "
            f"each answer is in this group.\n{lines}")


def requests(model, test, n, draws):
    base = {"model": model, "think": "low" if model.startswith("gpt-oss") else None,
            "options": {"temperature": 1.0}, "system": prompts.SYSTEM, "format": tests.SCHEMA}
    out = []
    for s in SAMPLES:
        x = load_sample(s)[ITEMS].to_numpy().astype(int)
        for d in range(draws if test == "sheets" else 1):
            people = [r.to_dict() for _, r in P.sample_personas(s, n, seed=10 + d).iterrows()]
            for k in (SHEET_SIZES if test == "sheets" else [0]):
                cal = x[split(x, d)[0][:k]]
                for p in people:
                    seed = providers.stable_seed(test, s, d, k, p["persona_id"])
                    text = P.core_text(p)
                    if k:
                        text += "\n\n" + sheets_text(cal, np.random.default_rng(seed))
                    out.append({**base, "key": f"{model}|{test}|{s}|{d}|{k}|{p['persona_id']}", "seed": seed,
                                "prompt": prompts.respondent_prompt(text),
                                "meta": {"test": test, "cell": s, "draw": d, "n_local": k,
                                         "persona_id": p["persona_id"]}})
    return out


def evaluate(run):
    rows = []
    for f in sorted((RESULTS / "llm_raw" / run).glob("*.jsonl")):
        for line in providers.read_cache(f):
            scores, status = parse.parse_items(line["response"])
            rows.append({k: line[k] for k in ("model", "test", "cell", "draw", "n_local")} | scores | {"ok": status == "ok"})
    llm = pd.DataFrame(rows)
    print(llm.groupby(["model", "test"]).ok.agg(["size", "mean"]).to_string())
    real = {s: load_sample(s)[ITEMS].to_numpy().astype(int) for s in SAMPLES}
    out = []

    def add(s, d, n, name, z, cal=None):
        x, ev = real[s], split(real[s], d)[1]
        seen = {tuple(r) for r in cal} if cal is not None else set()
        out.append({"sample": s, "draw": d, "n_local": n, "generator": name, "n_syn": len(z),
                    "c2st_auc": distance.c2st_auc(ev, z, d), "total_error": abs(z.sum(1).mean() - x.sum(1).mean()),
                    "item9_error_pp": 100 * abs((z[:, 8] > 0).mean() - (x[:, 8] > 0).mean()),
                    "item9_pct": 100 * (z[:, 8] > 0).mean(),
                    "copied_pct": 100 * np.mean([tuple(r) in seen for r in z]) if seen else np.nan})

    for (s, d, n), g in llm[llm.ok].groupby(["cell", "draw", "n_local"]):
        perm = split(real[s], d)[0]
        cal = real[s][perm[:n]] if n else None
        for (model, test), h in g.groupby(["model", "test"]):
            add(s, d, n, f"{model} {test}", h[ITEMS].to_numpy().astype(int), cal)
        if n:
            rng = np.random.default_rng(1000 + d)
            pool = np.vstack([y[rng.choice(len(y), 300, replace=False)] for p, y in real.items()
                              if COUNTRY.get(p, p) != COUNTRY.get(s, s)])
            add(s, d, n, "local copula, borrowed correlations", local.borrowed_copula(cal, pool).sample(local.N_SYN, d), cal)
            add(s, d, n, "local sheets resampled", cal[rng.integers(0, n, local.N_SYN)], cal)
            try:
                add(s, d, n, "local copula", GaussianCopula(cal).sample(local.N_SYN, d), cal)
            except Exception:
                print(f"local copula failed: {s} draw {d} n={n}")
    t = pd.DataFrame(out)
    t.to_csv(RESULTS / f"{run}.csv", index=False)
    with pd.option_context("display.width", 220, "display.float_format", "{:.2f}".format):
        print(t.groupby(["n_local", "generator"])[["c2st_auc", "total_error", "item9_error_pp", "copied_pct"]].mean().to_string())
        for k in ("c2st_auc", "item9_pct"):
            print(f"\n{k}\n" + t.pivot_table(index=["n_local", "generator"], columns="sample", values=k)[list(SAMPLES)].to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "evaluate"])
    ap.add_argument("--run", default="local_prompt")
    ap.add_argument("--models", nargs="+", default=[])
    ap.add_argument("--tests", nargs="+", default=["sheets", "repeat"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--draws", type=int, default=2)
    args = ap.parse_args()
    if args.step == "evaluate":
        evaluate(args.run)
        raise SystemExit
    for test in args.tests:
        for model in args.models:
            cache = RESULTS / "llm_raw" / args.run / f"{providers.safe_name(model)}.jsonl"
            reqs = requests(model, test, args.n, args.draws)
            print(f"{model} {test}: {len(reqs)} requests", flush=True)
            providers.run_requests(reqs, cache, keep_logprobs=False, progress_every=200)
            (cache.parent / f"model_{providers.safe_name(model)}.json").write_text(json.dumps(providers.model_digest(model)))
