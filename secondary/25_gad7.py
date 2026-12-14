# Does the pattern found for the PHQ-9 also hold for the GAD-7? Follows docs/gad7_plan.md.
# Usage: 25_gad7.py flow;   25_gad7.py run --models ...;   25_gad7.py analyse
import argparse
import importlib
import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts" / "sources")]
conf = importlib.import_module("22_confirmatory")
from phqsources.fidelity import polychoric  # noqa: E402
from phqsources.llm import personas, prompts, providers  # noqa: E402

DATA, RES, CACHE = ROOT / "data", ROOT / "results/gad7", ROOT / "results/llm_raw/gad7"
GAD = [f"q{i}" for i in range(1, 8)]
ITEM_TEXT = ["Feeling nervous, anxious, or on edge", "Not being able to stop or control worrying", "Worrying too much about different things",
             "Trouble relaxing", "Being so restless that it is hard to sit still", "Becoming easily annoyed or irritable",
             "Feeling afraid, as if something awful might happen"]
COUNTRY = {"Mexico": "Mexico", "UK": "the United Kingdom", "Lithuania": "Lithuania", "Germany": "Germany", "Poland": "Poland", "China": "China", "Indonesia": "Indonesia"}
STUDENTS = ("Mexico", "UK", "Lithuania", "Germany")
SCHEMA = {"type": "object", "properties": {q: {"type": "integer", "enum": [0, 1, 2, 3]} for q in GAD}, "required": GAD}
N_LLM, DRAWS, R_DRAWS = 100, 200, 100


# ---------------------------------------------------------------- data
def raw(name):
    # GAD-7 items on a 0-3 scale, female (None = code not documented), age
    import pyreadstat
    held = DATA / "heldout"
    if name == "Mexico":
        x = pd.read_csv(DATA / "figshare_mexico.csv")
        return x[[f"gad{i}" for i in range(1, 8)]], x["gender"].map({"m": 0, "f": 1}), x["age"]
    if name == "UK":  # sex at birth: 1 male, 2 female
        x = pd.read_excel(DATA / "figshare_uk.xlsx")
        return x[[f"GAD7_{i}" for i in range(1, 8)]], x["Sex"].map({1: 0, 2: 1}), x["Age"]
    if name == "Lithuania":
        x = pyreadstat.read_sav(str(DATA / "plos_lithuania.sav"))[0]
        return x[[f"GAD7_{i}" for i in range(1, 8)]], x["qgender"].map({0: 0, 1: 1}), x["age"]
    if name == "Germany":  # coded 1-4, 0 = missing
        x = pd.read_csv(next((held / "germany").glob("*.csv")), sep=None, engine="python", encoding="utf-8-sig")
        return x[[f"GAD_{i}" for i in range(1, 8)]] - 1, None, x["Age"]
    if name == "Poland":
        x = pd.read_csv(held / "poland/p", sep="\t", encoding="latin1")
        return x[[f"Gad7_{i}" for i in range(1, 8)]], None, x["Age"]
    if name == "China":
        x = pd.read_excel(held / "china/raw_data.xlsx", sheet_name="Raw data")
        x = x[x["include"] == 1]
        return x[[f"gad{i}" for i in range(1, 8)]], x["gender"].map({1: 0, 2: 1}), x["age"]
    x = pyreadstat.read_sav(str(next((held / "indonesia").glob("*.sav"))), encoding="latin1")[0]
    return x[[f"GAD_{i}" for i in range(1, 8)]], x["Gender"].map({1: 0, 2: 1}), x["Age"]


def load(name):
    items, female, age = raw(name)
    items = items.apply(pd.to_numeric, errors="coerce").set_axis(GAD, axis=1)
    age = pd.to_numeric(age, errors="coerce")
    valid, adult = items.isin(range(4)).all(axis=1), age >= 18
    known = pd.Series(True, index=items.index) if female is None else female.notna()
    keep = valid & adult & known
    out = items[keep].astype(int).assign(female=None if female is None else female[keep].astype(int), age=age[keep].astype(int))
    flow = {"records": len(items), "incomplete_or_invalid_items": int((~valid).sum()), "under_18_or_no_age": int((valid & ~adult).sum()),
            "sex_not_usable": int((valid & adult & ~known).sum()), "kept": int(keep.sum())}
    return out.reset_index(drop=True), flow


# ---------------------------------------------------------------- generation
def prompt(name, r):
    sex = "" if r["female"] is None or pd.isna(r["female"]) else (" woman" if r["female"] else " man")
    who = f"{personas._article(r['age'])} {int(r['age'])}-year-old{sex}"
    text = f"You are {who}, a university student in {COUNTRY[name]}." if name in STUDENTS else f"You are {who} living in {COUNTRY[name]}."
    scale = "; ".join(f"{v} = {label}" for v, label in enumerate(prompts.OPTIONS))
    items = "\n".join(f"q{i}. {t}" for i, t in enumerate(ITEM_TEXT, 1))
    keys = ", ".join(f'"{k}": <0-3>' for k in GAD)
    return f"{text}\n\n{prompts.STEM}\nAnswer each item with a number: {scale}.\n\n{items}\n\nReply with JSON only, in this form: {{{keys}}}"


def run(models):
    data = {s: load(s)[0] for s in COUNTRY}
    for model in models:
        cache, reqs = CACHE / f"{providers.safe_name(model)}.jsonl", []
        for s, d in data.items():
            who = d.iloc[np.random.default_rng(0).integers(0, len(d), N_LLM)]
            for i, (_, r) in enumerate(who.iterrows()):
                reqs.append({"model": model, "think": "low" if model.startswith("gpt-oss") else None, "options": {"temperature": 1.0}, "key": f"{model}|{s}|{i:03d}",
                             "seed": providers.stable_seed("gad7", s, i), "system": prompts.SYSTEM, "prompt": prompt(s, r), "format": SCHEMA, "meta": {"cell": s}})
        print(f"{model}: {len(reqs)} requests", flush=True)
        providers.run_requests(reqs, cache, keep_logprobs=False, progress_every=100)
        (CACHE / f"model_{providers.safe_name(model)}.json").write_text(json.dumps(providers.model_digest(model)))


def read():
    out = []
    for f in sorted(CACHE.glob("*.jsonl")):
        for line in providers.read_cache(f):
            try:
                v = json.loads(line["response"])
                ok = all(v[q] in (0, 1, 2, 3) for q in GAD)
            except (ValueError, KeyError, TypeError):
                v, ok = {}, False
            out.append({"model": line["model"], "cell": line["cell"], "ok": ok, **({q: int(v[q]) for q in GAD} if ok else {})})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- analysis
def pairwise(x):
    k = x.shape[1]
    r = np.eye(k)
    for i, j in zip(*np.triu_indices(k, 1)):
        r[i, j] = r[j, i] = polychoric(x[:, i], x[:, j])
    return r


def describe(x):
    return {"r": pairwise(x), "severity": x.sum(1).mean()}


def gap(r, true, other):
    # mean error of r and of the borrowed correlations on the pairs defined in r
    up = np.triu_indices(len(true), 1)
    ok = ~np.isnan(r[up]) & ~np.isnan(true[up])
    e = lambda z: np.abs(z - true)[up][ok].mean() if ok.any() else np.nan
    return e(r), e(other), int(ok.sum())


def local(s, x, n, draw, true, don, with_r):
    cal = x[np.random.default_rng([n, draw]).choice(len(x), n, replace=False)]
    out = [{"part": "severity", "source": "local", "sample": s, "n": n, "draw": draw, "error": abs(cal.sum(1).mean() - true["severity"])}]
    if with_r:
        e, b, pairs = gap(pairwise(cal), true["r"], don["r"])
        out.append({"part": "correlations", "source": "local", "sample": s, "n": n, "draw": draw, "error": e, "borrowed_same_pairs": b, "pairs": pairs})
    return out


def errors(data, donors, sim, jobs):
    rows, todo = [], []
    models = sorted(sim.model.unique()) if len(sim) else []
    llm_r = {m: pairwise(sim.loc[(sim.model == m) & sim.ok, GAD].to_numpy().astype(int)) for m in models}
    for s, x in data.items():
        true, don = describe(x), donors[s]
        rows += [{"part": "severity", "source": "borrowed", "sample": s, "error": abs(don["severity"] - true["severity"]), "value": don["severity"], "true": true["severity"]},
                 {"part": "correlations", "source": "borrowed", "sample": s, "error": gap(don["r"], true["r"], don["r"])[0]}]
        for m in models:
            v = sim.loc[(sim.model == m) & (sim.cell == s) & sim.ok, GAD].astype(int).sum(axis=1).mean()
            e, b, pairs = gap(llm_r[m], true["r"], don["r"])
            rows += [{"part": "severity", "source": m, "sample": s, "error": abs(v - true["severity"]), "value": v, "true": true["severity"]},
                     {"part": "correlations", "source": m, "sample": s, "error": e, "borrowed_same_pairs": b, "pairs": pairs}]
        todo += [(s, x, n, d, true, don, n in conf.R_SIZES and d < R_DRAWS) for n in conf.SIZES if n <= conf.MAX_SHARE * len(x) for d in range(DRAWS)]
    return pd.DataFrame(rows + sum(Parallel(jobs)(delayed(local)(*t) for t in todo), []))


def decisions(err, models, bench_r, bench_s):
    names = list(err["sample"].unique())
    by = lambda part, src, n=None, col="error": err[(err.part == part) & (err.source == src) & (err.n.eq(n) if n else True)].groupby("sample")[col].mean().reindex(names)
    out = []

    def add(h, model, better, worse):
        out.append({"hypothesis": h, "model": model, **conf.verdict(better, worse, len(names))})

    add("G1", "", by("correlations", "local", bench_r, "borrowed_same_pairs"), by("correlations", "local", bench_r))
    for m in models:
        few = err[(err.part == "correlations") & (err.source == m)].pairs.min() < conf.MIN_PAIRS
        add("G2", m, by("correlations", m, col="borrowed_same_pairs") * (np.nan if few else 1), by("correlations", m))
    for h, src in [("G3a", "borrowed")] + [("G3b", m) for m in models]:
        add(h, "" if src == "borrowed" else src, by("severity", "local", bench_s), by("severity", src))
    return pd.DataFrame(out).assign(benchmark_r=bench_r, benchmark_severity=bench_s)


def analyse(jobs):
    warnings.filterwarnings("ignore")
    data = {s: load(s)[0][GAD].to_numpy().astype(int) for s in COUNTRY}
    fits = {s: describe(x) for s, x in data.items()}
    donors = {s: {k: np.mean([fits[o][k] for o in fits if o != s], axis=0) for k in ("r", "severity")} for s in fits}
    sim = read()
    models = sorted(sim.model.unique()) if len(sim) else []
    if models:
        print(sim.groupby("model").ok.agg(["size", "mean"]).to_string())
    err = errors(data, donors, sim, jobs)
    dec = pd.concat([decisions(err, models, 25, 25), decisions(err, models, 50, 10)])
    RES.mkdir(parents=True, exist_ok=True)
    err.to_csv(RES / "errors.csv", index=False)
    dec.to_csv(RES / "decisions.csv", index=False)
    show = err.assign(source=err.source.where(err.source != "local", "local " + err.n.fillna(0).astype(int).astype(str)))
    print("\nDECISIONS\n" + dec.to_string(index=False, float_format="{:.3f}".format))
    print("\nERROR PER SAMPLE\n" + show.groupby(["part", "source", "sample"]).error.mean().unstack()[list(COUNTRY)].assign(mean=lambda d: d.mean(axis=1)).round(3).to_string())
    print("\nSEVERITY\n" + err[err.part.eq("severity") & err.value.notna()].pivot(index="source", columns="sample", values="value")[list(COUNTRY)].round(2).to_string())
    print("real  " + "  ".join(f"{s} {f['severity']:.2f}" for s, f in fits.items()))


def check_committed():
    files = ["docs/gad7_plan.md", "secondary/25_gad7.py", "phqsources"]
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    if git("status", "--short", "--ignored", "--", *files[:2]) or git("status", "--short", "--", "phqsources") or len(git("ls-files", *files[:2]).splitlines()) != 2:
        raise SystemExit("Commit docs/gad7_plan.md and secondary/25_gad7.py first.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["flow", "run", "analyse"])
    ap.add_argument("--models", nargs="+", default=["qwen2.5:7b-instruct-fp16", "llama3.1:8b-instruct-fp16", "gpt-oss:20b"])
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    if args.step == "flow":
        print(pd.DataFrame({s: load(s)[1] for s in COUNTRY}).T.to_string())
    else:
        check_committed()
        run(args.models) if args.step == "run" else analyse(args.jobs)
