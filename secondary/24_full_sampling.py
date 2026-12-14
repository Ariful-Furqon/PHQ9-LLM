# Sensitivity analysis: the LLM runs again with plain sampling at temperature 1 (top-p 1, no top-k) instead of Ollama's defaults (0.9 and 40).
# Same personas and same local respondents as the first draw of the main runs. See docs/analysis_plan_addendum.md, section 4.
# Usage: 24_full_sampling.py run --models ... [--pilot];   24_full_sampling.py analyse [--pilot]
import argparse
import importlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts" / "sources")]
conf = importlib.import_module("22_confirmatory")
from phqsources.data import ITEMS, SAMPLES, load_sample  # noqa: E402
from phqsources.llm import providers  # noqa: E402

FULL = {"temperature": 1.0, "top_p": 1.0, "top_k": 0}
RES = ROOT / "results"


def run(args, name):
    data = conf.load(args.pilot)
    for model in args.models:
        cache = RES / "llm_raw" / name / f"{providers.safe_name(model)}.jsonl"
        for test in ("simulate", "sheets"):
            reqs = [{**r, "options": FULL} for r in conf.requests(model, test, data, 100, 1, 0)]
            print(f"{model} {test}: {len(reqs)} requests", flush=True)
            providers.run_requests(reqs, cache, keep_logprobs=False, progress_every=200)
        (cache.parent / f"model_{providers.safe_name(model)}.json").write_text(json.dumps(providers.model_digest(model)))


def analyse(args, name):
    warnings.filterwarnings("ignore")
    main = RES / ("pilot_confirmatory" if args.pilot else "confirmatory")
    data = {s: d[ITEMS].to_numpy().astype(int) for s, d in conf.load(args.pilot).items()}
    fits = dict(zip(SAMPLES, Parallel(args.jobs)(delayed(conf.describe)(load_sample(s)[ITEMS].to_numpy().astype(int)) for s in SAMPLES)))
    don, base = {s: conf.donors_for(s, fits) for s in data}, pd.read_csv(main / "errors.csv")
    local, rows, verdicts, per = base[base.source == "local"], [], [], []
    for label, runs in (("default", ["decisive", "local_prompt"] if args.pilot else ["confirmatory"]), ("full", [name])):
        sim, _ = conf.read(runs, list(data))
        print(label, "valid:", sim.groupby(["model", "test"]).ok.agg(["size", "mean"]).to_string())
        sim = sim[(sim.draw == 0) & sim.test.isin(["simulate", "sheets"])]
        models = sorted(sim.model.unique())
        err = pd.concat([conf.source_errors(data, don, sim, sim.iloc[:0], 0, 0, args.jobs), local])
        pat = conf.pattern_rows(data, don, sim)
        verdicts.append(conf.decisions(err, pat, models, list(data)).assign(sampling=label))
        per += [err[err.source != "local"].assign(sampling=label), pat.assign(part="auc", sampling=label)]
        alone = sim[(sim.test == "simulate") & sim.ok]
        for m in models:
            e = err[err.source == f"simulated {m}"].set_index("sample")
            p = lambda part: e[e.part == part]
            z = alone[alone.model == m]
            tot = z[ITEMS].astype(int).sum(axis=1)
            sev = p("severity")
            rows.append({"sampling": label, "model": m, "r_error": p("correlations").error.mean(), "pairs": p("correlations").pairs.min(),
                         "severity_error": sev.error.mean(), "item9_error": p("item9").error.mean(), "item9_min": p("item9").value.min(), "item9_max": p("item9").value.max(),
                         "slope": np.polyfit(sev.true, sev.value, 1)[0], "sd_total": tot.groupby(z.cell).std().mean(),
                         **{f"auc{n}": pat[(pat.generator == m) & (pat.n == n)].c2st_auc.mean() for n in conf.SHEETS}})
        rows.append({"sampling": label, "model": "copula", **{f"auc{n}": pat[(pat.generator == "copula") & (pat.n == n)].c2st_auc.mean() for n in conf.SHEETS}})
    rows.append({"sampling": "", "model": "real", "sd_total": np.mean([x.sum(1).std() for x in data.values()])})
    out = RES / name
    out.mkdir(exist_ok=True)
    for key, t in (("summary", pd.DataFrame(rows)), ("decisions", pd.concat(verdicts)), ("per_sample", pd.concat(per))):
        t.to_csv(out / f"{key}.csv", index=False)
        if key != "per_sample":
            print(f"\n{key.upper()}\n" + t.to_string(index=False, float_format="{:.3f}".format))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "analyse"])
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--models", nargs="+", default=[])
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    if not args.pilot:
        conf.check_committed()
    folder = ("pilot_" if args.pilot else "") + "full_sampling"
    run(args, folder) if args.step == "run" else analyse(args, folder)
