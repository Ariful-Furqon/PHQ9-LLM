# Confirmatory study, following docs/analysis_plan.md. Held-out samples need the plan and code committed; --pilot does not.
#   flow:     exclusions per held-out sample (counts only, no PHQ-9 results)
#   run:      generate LLM respondents;   analyse: errors, decisions and secondary results
# Usage: 22_confirmatory.py run --models qwen2.5:7b-instruct-fp16 ...
#        22_confirmatory.py analyse --pilot --runs decisive local_prompt   (test on pilot samples)
import argparse
import importlib
import json
import subprocess
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import RESULTS, ROOT
from joblib import Parallel, delayed
from scipy import stats

from phqsources import distance, heldout
from phqsources.baselines import GaussianCopula, _nearest_correlation
from phqsources.data import ITEMS, SAMPLES, load_sample
from phqsources.fidelity import polychoric
from phqsources.llm import parse, personas as P, prompts, providers

borrow = importlib.import_module("19_borrow_or_measure")
tests = importlib.import_module("15_decisive_tests")
sheets = importlib.import_module("17_local_prompt")

IU = np.triu_indices(9, 1)
SIZES = [5, 10, 25, 50, 100, 200]
R_SIZES = [25, 50, 100, 200]
SHEETS = [10, 50]
BENCH = 25  # local respondents used as benchmark in H1, H3 and H4
N_SYN = 100
MAX_SHARE = 0.20    # a local sample is at most this share of the target sample
MIN_PAIRS = 10      # fewest item pairs for which H2 can be judged
MIN_VALID = 0.95
AGREE = 5 / 6       # share of samples that must agree


# ---------------------------------------------------------------- generation
def persona(name, r):
    if name in SAMPLES:
        return P.core_text(r)
    age, country = int(r["age"]), heldout.COUNTRY[name]
    sex = "" if r["female"] is None or pd.isna(r["female"]) else (" woman" if r["female"] else " man")
    who = f"{P._article(age)} {age}-year-old{sex}"
    return f"You are {who}, a university student in {country}." if name in heldout.STUDENTS \
        else f"You are {who} living in {country}."


def ask_prompt(name):
    if name in SAMPLES:
        return tests.ask_prompt(name)
    country = heldout.COUNTRY[name]
    group = (f"university students aged 18 or older in {country}" if name in heldout.STUDENTS
             else f"adults aged 18 or older living in {country}")
    return tests.ask_prompt("NHANES").replace(tests.group_text("NHANES"), group)


def permutation(n, draw):
    return np.random.default_rng(1000 + draw).permutation(n)


def requests(model, test, data, n, draws, n_ask):
    base = {"model": model, "think": "low" if model.startswith("gpt-oss") else None, "options": {"temperature": 1.0}}
    out = []
    for s, d in data.items():
        if test == "ask":
            for r in range(n_ask):
                out.append({**base, "key": f"{model}|ask|{s}|{r}", "prompt": ask_prompt(s), "format": tests.ASK_SCHEMA,
                            "seed": providers.stable_seed("ask", s, r), "meta": {"test": test, "cell": s, "draw": r}})
            continue
        x = d[ITEMS].to_numpy().astype(int)
        for dr in range(draws if test == "sheets" else 1):
            # ages and sexes of randomly drawn respondents; their answers are never used for the persona
            who = P.demographics(s) if s in SAMPLES else d
            rows = who.iloc[np.random.default_rng(10 + dr if test == "sheets" else 0).integers(0, len(who), n)]
            rows = rows.astype(object).where(rows.notna(), None)
            for k in (SHEETS if test == "sheets" else [0]):
                cal = x[permutation(len(x), dr)[:k]]
                for i, (_, r) in enumerate(rows.iterrows()):
                    pid = f"{s}-{dr}-{i:03d}"
                    seed = providers.stable_seed(test, s, dr, k, pid)
                    text = persona(s, {**r.to_dict(), "population": s})
                    if k:
                        text += "\n\n" + sheets.sheets_text(cal, np.random.default_rng(seed))
                    out.append({**base, "key": f"{model}|{test}|{s}|{dr}|{k}|{pid}", "seed": seed, "system": prompts.SYSTEM,
                                "prompt": prompts.respondent_prompt(text), "format": tests.SCHEMA,
                                "meta": {"test": test, "cell": s, "draw": dr, "n_local": k, "persona_id": pid}})
    return out


def read(runs, cells):
    sim, ask = [], []
    for run in runs:
        for f in sorted((RESULTS / "llm_raw" / run).glob("*.jsonl")):
            for line in providers.read_cache(f):
                if line["cell"] not in cells or line["test"] not in ("simulate", "sheets", "ask"):
                    continue
                meta = {"model": line["model"], "test": line["test"], "cell": line["cell"],
                        "draw": line.get("draw", 0), "n_local": line.get("n_local", 0)}
                if line["test"] == "ask":
                    try:
                        v = {k: float(json.loads(line["response"])[k]) for k in tests.ASK_KEYS}
                        ok = all(0 <= v[k] <= hi for k, hi in tests.ASK_KEYS.items())
                    except (ValueError, KeyError, TypeError):
                        v, ok = {}, False
                    ask.append({**meta, **v, "ok": ok})
                else:
                    scores, status = parse.parse_items(line["response"])
                    sim.append({**meta, **scores, "ok": status == "ok"})
    return pd.DataFrame(sim), pd.DataFrame(ask)


# ---------------------------------------------------------------- sources
def pairwise(x):
    r = np.eye(9)
    for i, j in zip(*IU):
        r[i, j] = r[j, i] = polychoric(x[:, i], x[:, j])  # NaN where an item never varies
    return r


def donors_for(target, fits, merge=False):
    # Unweighted mean of donor correlations and answer proportions; never the target's own country.
    c = lambda s: borrow.COUNTRY.get(s, s)
    use = {s: f for s, f in fits.items() if c(s) != c(target)}
    groups = {}
    for s in use:
        groups.setdefault(c(s) if merge else s, []).append(s)
    avg = lambda key: np.mean([np.mean([use[s][key] for s in g], axis=0) for g in groups.values()], axis=0)
    return {k: avg(k) for k in ("r", "p", "hi")}


def describe(x):
    return {"r": pairwise(x), "p": np.array([np.bincount(x[:, j], minlength=4) / len(x) for j in range(9)]),
            "hi": 100 * (x.sum(1) >= 10).mean()}


def values(x):
    return {"severity": x.sum(1).mean(), "item9": 100 * (x[:, 8] > 0).mean(), "pct10": 100 * (x.sum(1) >= 10).mean()}


def paired(r_source, r_borrowed, r_true):
    # Both correlation sources on the item pairs defined for both.
    ok = ~np.isnan(r_source[IU]) & ~np.isnan(r_true[IU])
    e = lambda r: np.abs(r - r_true)[IU][ok].mean() if ok.any() else np.nan
    return e(r_source), e(r_borrowed), int(ok.sum())


def local_rows(s, x, n, draw, true, don, with_r):
    rng = np.random.default_rng([n, draw])
    cal = x[rng.choice(len(x), n, replace=False)]
    v = values(cal)
    out = [{"part": k, "source": "local", "sample": s, "n": n, "draw": draw, "error": abs(v[k] - true[k])} for k in v]
    if with_r:
        e, b, pairs = paired(pairwise(cal), don["r"], true["r"])
        out.append({"part": "correlations", "source": "local", "sample": s, "n": n, "draw": draw, "error": e,
                    "borrowed_same_pairs": b, "pairs": pairs})
    return out


def source_errors(data, donors, sim, ask, draws, r_draws, jobs):
    # One row per sample x source (x draw): error in correlations, severity, item 9 and % total >= 10.
    models = sorted(sim.model.unique()) if len(sim) else []
    alone = sim[(sim.test == "simulate") & sim.ok] if len(sim) else sim
    llm_r = {m: pairwise(alone[alone.model == m][ITEMS].to_numpy().astype(int)) for m in models}
    rows, jobs_todo = [], []
    for s, x in data.items():
        true, don = {**values(x), **describe(x)}, donors[s]
        for part, v in (("severity", (don["p"] * np.arange(4)).sum()), ("item9", 100 * (1 - don["p"][8, 0])), ("pct10", don["hi"])):
            rows.append({"part": part, "source": "borrowed", "sample": s, "error": abs(v - true[part]), "value": v, "true": true[part]})
        rows.append({"part": "correlations", "source": "borrowed", "sample": s, "error": np.abs(don["r"] - true["r"])[IU].mean()})
        for m in models:
            e, b, pairs = paired(llm_r[m], don["r"], true["r"])
            rows.append({"part": "correlations", "source": f"simulated {m}", "sample": s, "error": e, "borrowed_same_pairs": b, "pairs": pairs})
            z = alone[(alone.model == m) & (alone.cell == s)][ITEMS].to_numpy().astype(int)
            v = values(z)
            rows += [{"part": k, "source": f"simulated {m}", "sample": s, "error": abs(v[k] - true[k]), "value": v[k], "true": true[k]} for k in v]
            a = ask[(ask.model == m) & (ask.cell == s) & ask.ok] if len(ask) else ask
            for part, key in (("severity", "mean_total"), ("item9", "pct_item9_any"), ("pct10", "pct_total_10_or_more")):
                if len(a):
                    rows.append({"part": part, "source": f"asked {m}", "sample": s, "error": abs(a[key].mean() - true[part]),
                                 "value": a[key].mean(), "true": true[part]})
        for n in SIZES:
            if n <= MAX_SHARE * len(x):
                jobs_todo += [(s, x, n, d, true, don, n in R_SIZES and d < r_draws) for d in range(draws)]
    res = Parallel(n_jobs=jobs)(delayed(local_rows)(*j) for j in jobs_todo)
    return pd.DataFrame(rows + sum(res, []))


def pattern_rows(data, donors, sim):
    # H5: the LLM and the copula get the same n local respondents; classifier AUC against unseen respondents.
    out, g = [], sim[(sim.test == "sheets") & sim.ok]
    for (s, d, n), h in g.groupby(["cell", "draw", "n_local"]):
        x = data[s]
        perm = permutation(len(x), d)
        cal, ev, true, don = x[perm[:n]], x[perm[max(SHEETS):]][:800], values(x), donors[s]
        gens = {"copula": borrow.generate(_nearest_correlation(don["r"]), borrow.margins(cal, don["p"]), N_SYN, d)}
        gens |= {m: k[ITEMS].to_numpy().astype(int) for m, k in h.groupby("model")}
        for name, z in gens.items():
            v = values(z)
            out.append({"sample": s, "draw": d, "n": n, "generator": name, "n_syn": len(z), "c2st_auc": distance.c2st_auc(ev, z, d),
                        "severity": abs(v["severity"] - true["severity"]), "item9": abs(v["item9"] - true["item9"])})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- decisions
def verdict(better, worse, n_expected):
    # better, worse: error per sample (Series). Predicted: better < worse on average and in at least 5 of 6 samples.
    d = pd.DataFrame({"b": better, "w": worse}).dropna()
    if len(d) < n_expected:
        return {"samples": len(d), "verdict": "not evaluable"}
    wins, mean = int((d.b < d.w).sum()), d.b.mean() < d.w.mean()
    many = wins >= int(np.ceil(AGREE * len(d) - 1e-9))
    return {"samples": len(d), "mean_predicted_better": d.b.mean(), "mean_predicted_worse": d.w.mean(), "wins": wins,
            "verdict": "supported" if mean and many else "mixed" if mean or many else "not supported"}


def decisions(err, pat, models, names):
    by = lambda part, source, n=None, col="error": (
        err[(err.part == part) & (err.source == source) & (err.n.eq(n) if n else True)].groupby("sample")[col].mean().reindex(names))
    out, k = [], len(names)
    add = lambda h, model, b, w: out.append({"hypothesis": h, "model": model, **verdict(b, w, k)})
    add("H1", "", by("correlations", "local", BENCH, "borrowed_same_pairs"), by("correlations", "local", BENCH))
    for m in models:
        src = f"simulated {m}"
        few = err[(err.part == "correlations") & (err.source == src)].pairs.min() < MIN_PAIRS
        b, w = by("correlations", src, col="borrowed_same_pairs"), by("correlations", src)
        add("H2", m, b * (np.nan if few else 1), w)
    for h, part in (("H3", "severity"), ("H4", "item9")):
        add(h + "a", "", by(part, "local", BENCH), by(part, "borrowed"))
        for m in models:
            add(h + "b", m, by(part, "local", BENCH), by(part, f"simulated {m}"))
    for n in SHEETS if len(pat) else []:
        auc = lambda g: pat[(pat.n == n) & (pat.generator == g)].groupby("sample").c2st_auc.mean().reindex(names)
        for m in models:
            add(f"H5 n={n}", m, auc("copula"), auc(m))
    return pd.DataFrame(out)


def overall(dec):
    g = dec.assign(h=dec.hypothesis.str[:2]).groupby("h").verdict
    return g.agg(lambda v: "supported" if (v == "supported").all() else "not supported in full: " + ", ".join(
        f"{n} {k}" for k, n in v.value_counts().items()))


def equivalent_n(err):
    # Smallest local sample whose mean error is below each source's, over samples that allow that size.
    out = []
    for part, g in err.groupby("part"):
        loc = g[g.source == "local"].groupby(["sample", "n"]).error.mean().unstack()
        for src, h in g[g.source != "local"].groupby("source"):
            e = h.set_index("sample").error
            ok = [int(n) for n in loc.columns if loc[n].mean() < e.reindex(loc[n].dropna().index).mean()]
            out.append({"part": part, "source": src, "mean_error": e.mean(), "local_respondents": min(ok) if ok else ">200"})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- steps
def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def check_committed():
    # The plan and code must be in git before held-out results exist, so that their date is on record.
    changed = git("status", "--short", "--", "docs/analysis_plan.md", "scripts", "phqsources")
    if changed:
        raise SystemExit("Held-out samples are locked: commit the plan and code first, or use --pilot.\n" + changed)


def load(pilot):
    if pilot:
        return {s: load_sample(s) for s in SAMPLES}
    return {s: heldout.load_heldout(s)[0] for s in heldout.HELDOUT}


def stamp(args, folder):
    info = {"commit": git("rev-parse", "HEAD"), "uncommitted": git("status", "--short"),
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "step": args.step, "models": args.models}
    with (folder / "provenance.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(info) + "\n")


def analyse(args, folder):
    warnings.filterwarnings("ignore")
    people = load(args.pilot)
    names = list(people)
    sim, ask = read(args.runs, names)
    valid = pd.concat([d.groupby(["model", "test"]).ok.agg(["size", "mean"]) for d in (sim, ask) if len(d)])
    print(valid.to_string())
    for (m, t), v in valid["mean"].items():
        if v < MIN_VALID:
            print(f"INCOMPLETE: {m} {t} has only {v:.0%} valid outputs")
    models = sorted(sim.model.unique())
    fits = dict(zip(SAMPLES, Parallel(n_jobs=args.jobs)(delayed(describe)(load_sample(s)[ITEMS].to_numpy().astype(int)) for s in SAMPLES)))

    def go(data, merge=False, llm=True):
        don = {s: donors_for(s, fits, merge) for s in data}
        none = sim.iloc[:0]
        err = source_errors(data, don, sim if llm else none, ask if llm else ask.iloc[:0], args.local_draws, args.r_draws, args.jobs)
        pat = pattern_rows(data, don, sim) if llm else none
        return err, pat, decisions(err, pat, models if llm else [], list(data))

    data = {s: d[ITEMS].to_numpy().astype(int) for s, d in people.items()}
    err, pat, dec = go(data)
    show = lambda t: print(t.to_string(index=False, float_format="{:.3f}".format))
    err.to_csv(folder / "errors.csv", index=False)
    pat.to_csv(folder / "patterns.csv", index=False)
    dec.to_csv(folder / "decisions.csv", index=False)
    print("\nDECISIONS")
    show(dec)
    print("\n" + overall(dec).to_string())
    print("\nERROR PER SAMPLE")
    e = err.assign(source=np.where(err.source == "local", "local n=" + err.n.fillna(0).astype(int).astype(str), err.source))
    print(e.pivot_table(index=["part", "source"], columns="sample", values="error", sort=False)[names].assign(
        mean=lambda t: t.mean(axis=1)).round(3).to_string())
    loc = e[e.source.str.startswith("local")].groupby(["part", "source", "sample"], sort=False).error
    loc.quantile([.025, .975]).unstack().to_csv(folder / "local_ranges.csv")
    print("\nH5: classifier AUC per sample (0.5 = indistinguishable)")
    print(pat.pivot_table(index=["n", "generator"], columns="sample", values="c2st_auc")[names].assign(mean=lambda t: t.mean(axis=1)).round(3).to_string())
    print("\nSECONDARY: severity and item 9 errors with the same local respondents")
    print(pat.groupby(["n", "generator"])[["severity", "item9"]].mean().round(2).to_string())
    print("\nSECONDARY: local respondents each source is worth")
    show(equivalent_n(err))
    half = err[(err.part == "item9") & err.source.str.startswith("simulated")]
    print("\nSECONDARY: persona-only item 9 below half the real prevalence")
    print((half.value < half.true / 2).groupby(half.source).agg(["sum", "size"]).to_string())
    print("\nSENSITIVITY: leave one target out (verdict per hypothesis)")
    for s in names:
        rest = [k for k in names if k != s]
        print(f"  without {s}: " + "; ".join(f"{k} {v.split(':')[0]}" for k, v in overall(decisions(
            err[err["sample"] != s], pat[pat["sample"] != s], models, rest)).items()))
    young = {s: d[d.age.between(18, 30)][ITEMS].to_numpy().astype(int) for s, d in people.items() if "age" in d and d.age.notna().any()}
    for label, dat, merge in (("targets aged 18-30", young, False), ("Bangladeshi donors merged", data, True)):
        print(f"\nSENSITIVITY: {label} (H1, H3a, H4a)")
        show(go(dat, merge, llm=False)[2])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["flow", "run", "analyse"])
    ap.add_argument("--pilot", action="store_true", help="use pilot samples instead of held-out samples")
    ap.add_argument("--run", default="confirmatory")
    ap.add_argument("--runs", nargs="+", help="caches to analyse (default: --run)")
    ap.add_argument("--models", nargs="+", default=[])
    ap.add_argument("--tests", nargs="+", default=["simulate", "ask", "sheets"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--n-ask", type=int, default=20)
    ap.add_argument("--local-draws", type=int, default=200)
    ap.add_argument("--r-draws", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    if args.step == "flow":
        print(pd.DataFrame({s: heldout.load_heldout(s)[1] for s in heldout.HELDOUT}).T.to_string())
        raise SystemExit
    if not args.pilot:
        check_committed()
    name = ("pilot_" if args.pilot else "") + args.run
    args.runs = args.runs or [name]
    folder = RESULTS / name
    folder.mkdir(parents=True, exist_ok=True)
    stamp(args, folder)
    if args.step == "analyse":
        analyse(args, folder)
        raise SystemExit
    data = load(args.pilot)
    for model in args.models:
        cache = RESULTS / "llm_raw" / name / f"{providers.safe_name(model)}.jsonl"
        for test in args.tests:
            reqs = requests(model, test, data, args.n, args.draws, args.n_ask)
            print(f"{model} {test}: {len(reqs)} requests", flush=True)
            providers.run_requests(reqs, cache, keep_logprobs=False, progress_every=200)
        (cache.parent / f"model_{providers.safe_name(model)}.json").write_text(json.dumps(providers.model_digest(model)))
