# Additional analyses of docs/analysis_plan_addendum.md, for the pilot samples or (--heldout) the target samples.
# It reads results/<run>/errors.csv and patterns.csv written by scripts/sources/22_confirmatory.py analyse.
# Usage: 23_robustness.py [--heldout] [--jobs 4]
import argparse
import importlib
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

PARTS = ["correlations", "severity", "item9", "pct10"]
TYPE = {"NHANES": "household", "Brazil": "household", "Peru": "household", "Poland": "household", "China": "household", "Indonesia": "household",
        "SriLanka": "household"}  # every other sample consists of students
N_BOOT = 10_000
WEIGHTS = [0, 5, 10, 20, 50]


def margins(cal, prior, w):
    p = np.array([np.bincount(cal[:, j], minlength=4) for j in range(9)])
    p = (p + w * prior) / (len(cal) + w)
    return conf.stats.norm.ppf(np.clip(np.cumsum(p, 1)[:, :-1], 1e-6, 1 - 1e-6))


def baseline_rows(s, x, don, d):
    # Generators with the same local respondents as the LLM, scored against the same unseen respondents.
    perm = conf.permutation(len(x), d)
    pool, true, out = x[perm[max(conf.SHEETS):]], conf.values(x), []
    r, eye = _nearest_correlation(don["r"]), np.eye(9)

    def add(name, n, ev, z):
        v = conf.values(z)
        out.append({"sample": s, "draw": d, "n": n, "generator": name, "c2st_auc": distance.c2st_auc(ev, z, d),
                    "severity": abs(v["severity"] - true["severity"]), "item9": abs(v["item9"] - true["item9"])})

    for n in conf.SHEETS:
        cal, ev = x[perm[:n]], pool[:800]
        for w in WEIGHTS:
            add(f"copula w={w}", n, ev, conf.borrow.generate(r, margins(cal, don["p"], w), conf.N_SYN, d))
        add("independent w=0", n, ev, conf.borrow.generate(eye, margins(cal, don["p"], 0), conf.N_SYN, d))
        add("independent w=10", n, ev, conf.borrow.generate(eye, margins(cal, don["p"], 10), conf.N_SYN, d))
        add("resampled", n, ev, cal[np.random.default_rng(d).integers(0, n, conf.N_SYN)])
    add("no local data", 0, pool[:800], conf.borrow.generate(r, margins(x[:0], don["p"], 10), conf.N_SYN, d))
    add("real", 0, pool[conf.N_SYN:][:800], pool[:conf.N_SYN])
    return out


def by_sample(err, part, source, n=None, col="error"):
    g = err[(err.part == part) & (err.source == source) & (err.n.eq(n) if n else True)]
    return g.groupby("sample")[col].mean()


def original_benchmarks(err, pat, models, names):
    out = []
    for h1, h34 in ((50, 10), (25, 25)):
        for bench, keep in ((h1, ["H1"]), (h34, ["H3a", "H3b", "H4a", "H4b"])):
            conf.BENCH = bench
            d = conf.decisions(err, pat.iloc[:0], models, names)
            out.append(d[d.hypothesis.isin(keep)].assign(benchmark=bench))
    conf.BENCH = 25
    return pd.concat(out)


def compare(err, sources):
    # Difference in mean error to 25 local respondents, bootstrap over samples, single draws, effective size.
    rng, out = np.random.default_rng(0), []
    for part in PARTS:
        loc = err[(err.part == part) & (err.source == "local")]
        per = loc.groupby(["sample", "n"]).error.mean().reset_index()
        a = (per.error * np.sqrt(per.n)).groupby(per["sample"]).mean()  # error is close to a / sqrt(n)
        l25 = loc[loc.n == 25]
        for src in sources:
            e = by_sample(err, part, src)
            if e.empty or e.isna().any():
                continue
            base = by_sample(err, part, "local", 25).reindex(e.index)
            diff = (e - base).to_numpy()
            boot = diff[rng.integers(0, len(diff), (N_BOOT, len(diff)))].mean(1)
            single = l25.assign(src=l25["sample"].map(e)).eval("error < src").groupby(l25["sample"]).mean()
            out.append({"part": part, "source": src, "error": e.mean(), "local25": base.mean(), "difference": diff.mean(),
                        "lo": np.quantile(boot, .025), "hi": np.quantile(boot, .975), "samples_worse_than_25": int((diff > 0).sum()),
                        "samples": len(diff), "p_single_25_closer": single.mean(), "p_single_min": single.min(),
                        "p_single_max": single.max(), "effective_n": (a.mean() / e.mean()) ** 2})
    return pd.DataFrame(out)


def constants(err, data, fits):
    # One value for every sample: the mean of the pilot samples, and the best constant chosen with knowledge of the targets.
    out = []
    pilot = {"severity": [(f["p"] * np.arange(4)).sum() for f in fits.values()], "item9": [100 * (1 - f["p"][8, 0]) for f in fits.values()],
             "pct10": [f["hi"] for f in fits.values()]}
    for part in PARTS[1:]:
        t = pd.Series({s: conf.values(x)[part] for s, x in data.items()})
        for name, c in (("mean of the pilot samples", np.mean(pilot[part])), ("best constant (median of the targets)", t.median())):
            out.append({"part": part, "constant": name, "value": c, "error": (t - c).abs().mean()})
    return pd.DataFrame(out)


def donor_sets(data, fits, jobs, r_draws):
    out, kind = [], lambda s: TYPE.get(s, "student")
    country = lambda s: conf.borrow.COUNTRY.get(s, s)
    sets = {"all donors": lambda t, s: True, "without Bangladesh 1": lambda t, s: s != "Bangladesh", "same type only": lambda t, s: kind(t) == kind(s)}
    for label, keep in sets.items():
        targets = {s: x for s, x in data.items() if not (label == "without Bangladesh 1" and s == "Bangladesh")}
        don = {t: conf.donors_for(t, {s: f for s, f in fits.items() if keep(t, s)}) for t in targets}
        none = pd.DataFrame()
        err = conf.source_errors(targets, don, none, none, 200, r_draws, jobs)
        d = conf.decisions(err, [], [], list(targets))
        out.append(d.assign(donors=label))
    return pd.concat(out)


def spearman(x):
    return pd.DataFrame(x).corr(method="spearman").to_numpy()


def h2_checks(data, fits, sim, models):
    out, alone = [], sim[(sim.test == "simulate") & sim.ok]
    rho = {s: spearman(load_sample(s)[ITEMS].to_numpy().astype(int)) for s in SAMPLES}
    iu, country = conf.IU, lambda s: conf.borrow.COUNTRY.get(s, s)
    for m in models:
        z = alone[alone.model == m]
        pooled = z[ITEMS].to_numpy().astype(int)
        constant = [c for c in ITEMS if z[c].nunique() < 2]
        share = (z[ITEMS].apply(lambda c: c.value_counts(normalize=True).iloc[0])).round(3).to_dict()
        for label, matrix in (("pooled", lambda s: spearman(pooled)), ("target-specific", lambda s: spearman(z[z.cell == s][ITEMS].to_numpy().astype(int)))):
            src, bor, pairs = [], [], []
            for s, x in data.items():
                don = np.mean([r for k, r in rho.items() if country(k) != country(s)], axis=0)
                e, b, k = conf.paired(matrix(s), don, spearman(x))
                src.append(e), bor.append(b), pairs.append(k)
            out.append({"model": m, "spearman": label, "pairs_min": min(pairs), "pairs_max": max(pairs), "llm_error": np.nanmean(src), "borrowed_error": np.nanmean(bor),
                        "samples_borrowed_better": int(np.sum(np.array(bor) < np.array(src))), "items_never_varying": " ".join(constant),
                        "largest_answer_share": " ".join(f"{k}:{v}" for k, v in share.items())})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--r-draws", type=int, default=20)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    if args.heldout:
        conf.check_committed()
    run = "confirmatory" if args.heldout else "pilot_confirmatory"
    src, out = ROOT / "results" / run, ROOT / "results" / ("robustness_targets" if args.heldout else "robustness_pilot")
    out.mkdir(exist_ok=True)
    err, pat = pd.read_csv(src / "errors.csv"), pd.read_csv(src / "patterns.csv")
    data = {s: d[ITEMS].to_numpy().astype(int) for s, d in conf.load(not args.heldout).items()}
    fits = dict(zip(SAMPLES, Parallel(args.jobs)(delayed(conf.describe)(load_sample(s)[ITEMS].to_numpy().astype(int)) for s in SAMPLES)))
    sim, _ = conf.read(["confirmatory"] if args.heldout else ["decisive", "local_prompt"], list(data))
    models = sorted(pat.generator[pat.generator != "copula"].unique())
    eig = {s: float(np.linalg.eigvalsh(conf.donors_for(s, fits)["r"]).min()) for s in data}
    print("smallest eigenvalue of the averaged donor matrix:", {k: round(v, 3) for k, v in eig.items()}, flush=True)

    def save(name, t):
        t.to_csv(out / f"{name}.csv", index=False)
        print(f"\n{name.upper()}\n" + t.to_string(index=False, float_format="{:.3f}".format), flush=True)

    save("original_benchmarks", original_benchmarks(err, pat, models, list(data)))
    save("compare", compare(err, ["borrowed"] + [f"{k} {m}" for k in ("simulated", "asked") for m in models]))
    save("constants", constants(err, data, fits))
    save("h2_checks", h2_checks(data, fits, sim, models))
    jobs = [(s, x, conf.donors_for(s, fits), d) for s, x in data.items() for d in range(args.draws)]
    base = pd.DataFrame(sum(Parallel(args.jobs)(delayed(baseline_rows)(*j) for j in jobs), []))
    base.to_csv(out / "baselines_per_draw.csv", index=False)
    save("baselines", base.groupby(["n", "generator", "sample"])[["c2st_auc", "severity", "item9"]].mean().groupby(["n", "generator"]).mean().reset_index())
    save("donor_sets", donor_sets(data, fits, args.jobs, args.r_draws))


if __name__ == "__main__":
    main()
