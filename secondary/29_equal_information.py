# Does the copula win because of the method or because of its donor information? See docs/equal_information_plan.md.
# The LLM gets the donor percentages and correlations that the copula uses; a second copula gets local respondents only.
# Usage: 29_equal_information.py run --models ... [--pilot] [--limit 5];   29_equal_information.py analyse
import argparse
import importlib
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts" / "sources")]
conf = importlib.import_module("22_confirmatory")
from phqsources import distance  # noqa: E402
from phqsources.baselines import _nearest_correlation  # noqa: E402
from phqsources.data import ITEMS, SAMPLES, load_sample  # noqa: E402
from phqsources.llm import providers  # noqa: E402

RES, WEIGHT = ROOT / "results", 10
MAIN = {True: ["decisive", "local_prompt"], False: ["confirmatory"]}
MARK = "\n\nBelow are the real answers of "


def donor_fits(jobs):
    xs = [load_sample(s)[ITEMS].to_numpy().astype(int) for s in SAMPLES]
    return dict(zip(SAMPLES, Parallel(jobs)(delayed(conf.describe)(x) for x in xs)))


def donor_text(don):
    p = "\n".join(f"q{j + 1}: " + ", ".join(f"{k} = {100 * v:.1f}%" for k, v in enumerate(row)) for j, row in enumerate(don["p"]))
    r = "\n".join(f"q{i + 1}: " + " ".join(f"{don['r'][i, j]:.2f}" for j in range(i)) for i in range(1, 9))
    return ("Average results of surveys of other groups of people, with the same questions.\n"
            "Percentage of people who gave each answer:\n" + p +
            "\nCorrelations between the items (each line gives the correlations of that item with q1, q2, and so on):\n" + r +
            f"\nThese groups may differ from this person's group. Give the percentages the weight of about {WEIGHT} people "
            "from the same group, and use the correlations to judge which answers go together.")


def requests(model, data, don):
    out = []
    for r in conf.requests(model, "sheets", data, conf.N_SYN, 1, 0):
        assert r["prompt"].count(MARK) == 1
        text = r["prompt"].replace(MARK, "\n\n" + donor_text(don[r["meta"]["cell"]]) + MARK)
        out.append({**r, "prompt": text, "key": r["key"].replace("|sheets|", "|donors|"), "meta": {**r["meta"], "test": "donors"}})
    return out


def check_same(model, data, pilot):
    # Personas and local respondents must equal those of the main runs; the order of the sheets may differ.
    def content(prompt):
        return prompt.split("\n")[0], sorted(re.findall(r"^(?:[0-3] ){8}[0-3]$", prompt, re.M))
    main, place = {}, lambda cell, n, pid: (cell, n, int(pid.split("-")[-1]))
    for run in MAIN[pilot]:
        f = RES / "llm_raw" / run / f"{providers.safe_name(model)}.jsonl"
        main |= {place(x["cell"], x["n_local"], x["persona_id"]): content(x["prompt"]) for x in (providers.read_cache(f) if f.exists() else [])
                 if x["test"] == "sheets" and x["draw"] == 0}
    reqs = conf.requests(model, "sheets", data, conf.N_SYN, 1, 0)
    same = sum(main.get(place(*(r["meta"][k] for k in ("cell", "n_local", "persona_id")))) == content(r["prompt"]) for r in reqs)
    print(f"{model}: {same} of {len(reqs)} requests have the persona and local respondents of the main run", flush=True)


def local_copula(cal, d):
    # Local margins and shrunken local correlations; nothing from the donors.
    rho = 2 * np.sin(np.pi / 6 * pd.DataFrame(cal).corr(method="spearman").to_numpy())
    mean = np.nanmean(rho[conf.IU]) if np.isfinite(rho[conf.IU]).any() else 0.0
    rho = (len(cal) * np.where(np.isfinite(rho), rho, mean) + WEIGHT * mean) / (len(cal) + WEIGHT)
    np.fill_diagonal(rho, 1.0)
    p = np.array([np.bincount(cal[:, j], minlength=4) for j in range(9)]) / len(cal)
    tau = conf.stats.norm.ppf(np.clip(np.cumsum(p, 1)[:, :-1], 1e-6, 1 - 1e-6))
    return conf.borrow.generate(_nearest_correlation(rho), tau, conf.N_SYN, d)


def rows(s, x, don, d, n, llm):
    perm, true, out = conf.permutation(len(x), d), conf.values(x), []
    cal, ev = x[perm[:n]], x[perm[max(conf.SHEETS):]][:800]
    gens = {("copula", "local"): local_copula(cal, d),
            ("copula", "local + donors"): conf.borrow.generate(_nearest_correlation(don["r"]), conf.borrow.margins(cal, don["p"]), conf.N_SYN, d)}
    for (method, info), z in (gens | llm).items():
        v = conf.values(z)
        out.append({"sample": s, "draw": d, "n": n, "method": method, "information": info, "n_syn": len(z), "c2st_auc": distance.c2st_auc(ev, z, d),
                    "severity": abs(v["severity"] - true["severity"]), "item9": abs(v["item9"] - true["item9"]), "item9_value": v["item9"]})
    return out


def read_donors(name):
    out = []
    for f in sorted((RES / "llm_raw" / name).glob("*.jsonl")):
        for x in providers.read_cache(f):
            scores, status = conf.parse.parse_items(x["response"])
            out.append({k: x[k] for k in ("model", "test", "cell", "draw", "n_local")} | scores | {"ok": status == "ok", "tokens": x.get("prompt_eval_count")})
    return pd.DataFrame(out)


def analyse(args):
    warnings.filterwarnings("ignore")
    fits, per, dec = donor_fits(args.jobs), [], []
    for study, pilot in (("Study 1", True), ("Study 2", False)):
        data = {s: d[ITEMS].to_numpy().astype(int) for s, d in conf.load(pilot).items()}
        don = {s: conf.donors_for(s, fits) for s in data}
        extra = read_donors(("pilot_" if pilot else "") + "equal_information")
        print(study, "\n" + extra.groupby("model").agg(answers=("ok", "size"), valid=("ok", "mean"), most_tokens=("tokens", "max")).to_string())
        sim, _ = conf.read(MAIN[pilot], list(data))
        sim = pd.concat([sim[sim.test == "sheets"].assign(information="local"), extra.assign(information="local + donors")])
        jobs = []
        for (s, d, n), g in sim[sim.ok].groupby(["cell", "draw", "n_local"]):
            jobs.append((s, data[s], don[s], d, n, {k: h[ITEMS].to_numpy().astype(int) for k, h in g.groupby(["model", "information"])}))
        t = pd.DataFrame(sum(Parallel(args.jobs)(delayed(rows)(*j) for j in jobs), [])).assign(study=study)
        per.append(t)
        for draws, u in (("first", t[t.draw == 0]), ("all", t)):
            for info, h in (("local", "E1"), ("local + donors", "E2")):
                if draws == "all" and h == "E2":
                    continue
                for n in conf.SHEETS:
                    auc = lambda m: u[(u.method == m) & (u.information == info) & (u.n == n)].groupby("sample").c2st_auc.mean().reindex(list(data))
                    for m in sorted(set(u.method) - {"copula"}):
                        dec.append({"study": study, "draws": draws, "comparison": h, "n": n, "model": m, **conf.verdict(auc("copula"), auc(m), len(data))})
    per, dec = pd.concat(per), pd.DataFrame(dec)
    out = RES / "equal_information"
    out.mkdir(exist_ok=True)
    per.to_csv(out / "per_sample.csv", index=False)
    dec.to_csv(out / "decisions.csv", index=False)
    cell = per[per.draw == 0].groupby(["study", "n", "method", "information"])[["c2st_auc", "severity", "item9"]].mean().reset_index()
    cell.to_csv(out / "summary.csv", index=False)
    for t in (cell, dec):
        print("\n" + t.to_string(index=False, float_format="{:.3f}".format))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "check", "analyse"])
    ap.add_argument("--pilot", action="store_true", help="samples of Study 1 instead of Study 2")
    ap.add_argument("--models", nargs="+", default=[])
    ap.add_argument("--limit", type=int, default=0, help="first requests only, stored apart")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    if args.step == "analyse":
        analyse(args)
        raise SystemExit
    data = conf.load(args.pilot)
    if args.step == "check":
        for model in args.models:
            check_same(model, data, args.pilot)
        raise SystemExit
    fits = donor_fits(args.jobs)
    don = {s: conf.donors_for(s, fits) for s in data}
    name = ("pilot_" if args.pilot else "") + "equal_information" + ("_smoke" if args.limit else "")
    for model in args.models:
        cache = RES / "llm_raw" / name / f"{providers.safe_name(model)}.jsonl"
        reqs = requests(model, data, don)
        reqs = reqs[-args.limit:] if args.limit else reqs
        print(f"{model} {name}: {len(reqs)} requests", flush=True)
        providers.run_requests(reqs, cache, keep_logprobs=False, progress_every=200)
        (cache.parent / f"model_{providers.safe_name(model)}.json").write_text(json.dumps(providers.model_digest(model)))
