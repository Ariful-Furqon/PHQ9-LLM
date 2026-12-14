# When is it better to borrow than to measure? Added after the results of the article were known, to explain them.
#   Local error: v/n. Borrowed error: tau^2 (1 + 1/K) + s^2/K (tau: SD between populations, K donors, s: their sampling error).
#   Both are equal at n* = v / (tau^2 (1 + 1/K) + s^2/K); below n* borrowing is more accurate on average.
# Usage: 26_when_to_borrow.py real;   26_when_to_borrow.py simulate --reps 150 --jobs 8
import argparse
import importlib
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "secondary")]
import borrow_copula as bc  # noqa: E402

RES = ROOT / "results/when_to_borrow"
MAD = np.sqrt(2 / np.pi)  # mean absolute error of a normal error with SD 1


def break_even(v, tau2, k, s2=0.0):
    return v / (tau2 * (1 + 1 / k) + s2 / k)


# ---------------------------------------------------------------- real samples
def parts(x):
    # value of every quantity and its single-respondent variance (None = taken from the local draws)
    up, tot = np.triu_indices(x.shape[1], 1), x.sum(1)
    return {"correlations": np.array(bc.summarize(x)["r"])[up], "severity": np.array([tot.mean()]), "item9": np.array([100 * (x[:, 8] > 0).mean()]) if x.shape[1] == 9 else None}


def local_sd(err, part, samples):
    # SD of the error of one respondent: the local error is close to a / sqrt(n)
    e = err[(err.part == part) & (err.source == "local") & err["sample"].isin(samples)]
    return (np.sqrt(e.n) * e.error).groupby([e["sample"], e.n]).mean().groupby("sample").mean() / MAD


def spread(values, sizes, v):
    # variance between populations, after removing the sampling error of each sample
    z = np.array(list(values.values()))
    noise = np.mean([v[s] ** 2 / sizes[s] for s in values])
    return max(z.var(axis=0, ddof=1).mean() - noise, 0), noise


def real():
    g = importlib.import_module("25_gad7")
    from phqsources.data import ITEMS, SAMPLES, load_sample
    from phqsources.heldout import HELDOUT, load_heldout
    one = {s: load_sample(s)[ITEMS].to_numpy().astype(int) for s in SAMPLES}
    two = {s: load_heldout(s)[0][ITEMS].to_numpy().astype(int) for s in HELDOUT}
    gad = {s: g.load(s)[0][g.GAD].to_numpy().astype(int) for s in g.COUNTRY}
    e1, e2, e3 = (pd.read_csv(ROOT / f"results/{f}/errors.csv") for f in ("pilot_confirmatory", "confirmatory", "gad7"))
    rows = []
    # (label, samples that give the spread, their errors, number of donors, samples with the observed errors)
    for label, base, eb, k, test, et in (("Study 1", one, e1, 6, one, e1), ("Study 1 to Study 2", one, e1, 7, two, e2), ("Study 2", two, e2, 7, two, e2), ("GAD-7", gad, e3, 6, gad, e3)):
        val = {s: parts(x) for s, x in base.items()}
        for part in ("correlations", "severity", "item9"):
            if val[next(iter(val))][part] is None:
                continue
            sd = local_sd(eb, part, list(base))
            tau2, noise = spread({s: v[part] for s, v in val.items()}, {s: len(x) for s, x in base.items()}, sd)
            v = (sd ** 2).mean()
            b = et[(et.part == part) & (et.source == "borrowed")].set_index("sample").error.mean()
            rows.append({"set": label, "part": part, "tau": np.sqrt(tau2), "single_sd": np.sqrt(v), "ratio": np.sqrt(tau2 / v), "donors": k,
                         "predicted_n": break_even(v, tau2, k, noise), "observed_n": (local_sd(et, part, list(test)).mean() * MAD / b) ** 2,
                         "predicted_error": MAD * np.sqrt(tau2 * (1 + 1 / k) + noise / k), "observed_error": b})
    RES.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "real.csv", index=False)
    print(out.round(3).to_string(index=False))


# ---------------------------------------------------------------- simulation
LEVELS = [(0, 0), (.1, .1), (.2, .25), (.3, .5), (.5, .75)]  # SD between populations: loadings (Fisher z), level (latent SD)
DONOR_N, KS, NS = 1000, (2, 6, 12), (25, 50, 100, 200)
STRUCTURES = {"5 items": (5, 1), "9 items": (9, 1), "9 items, two factors": (9, 2), "20 items": (20, 1)}


def population(k, factors, sd_load, sd_level, base, rng):
    load, cuts = base
    z = np.tanh(np.arctanh(load) + rng.normal(0, sd_load, k))
    block = np.arange(k) * factors // k
    r = np.outer(z, z) * np.where(block[:, None] == block[None], 1, .5)
    np.fill_diagonal(r, 1)
    while True:  # every item is endorsed by at least 1% of the population
        c = cuts - rng.normal(0, sd_level) - rng.normal(0, sd_level / 4, k)[:, None]
        if stats.norm.sf(c[:, 0]).min() > .01:
            return r, c


def mean_total(cuts):
    return stats.norm.sf(cuts).sum()


def one_run(name, level, rep):
    k, factors = STRUCTURES[name]
    rng = np.random.default_rng([list(STRUCTURES).index(name), level, rep])
    base = rng.uniform(.55, .85, k), np.sort(rng.normal([.1, .9, 1.5], .25, (k, 3)), axis=1)
    pops = [population(k, factors, *LEVELS[level], base, rng) for _ in range(max(KS) + 1)]
    up = np.triu_indices(k, 1)
    (r, cuts), donors = pops[0], []
    for rd, cd in pops[1:]:
        x = bc._draw(rd, cd, DONOR_N, rng)
        donors.append({"name": "", "n": DONOR_N, "r": np.array(bc.summarize(x)["r"]), "p": bc._proportions(x, 4)})
    out, meta = [], {"structure": name, "level": level, "rep": rep}
    spread_r, spread_s = np.var([p[0][up] for p in pops], axis=0, ddof=1).mean(), np.var([mean_total(p[1]) for p in pops], ddof=1)
    true = {"correlations": r[up], "severity": mean_total(cuts)}
    for d in KS:
        rb, pb = np.mean([q["r"] for q in donors[:d]], axis=0)[up], np.mean([q["p"] for q in donors[:d]], axis=0)
        out += [{**meta, "part": "correlations", "source": "borrowed", "size": d, "sq": ((rb - r[up]) ** 2).mean(), "abs": np.abs(rb - r[up]).mean(), "tau2": spread_r},
                {**meta, "part": "severity", "source": "borrowed", "size": d, "sq": ((pb * np.arange(4)).sum() - true["severity"]) ** 2,
                 "abs": abs((pb * np.arange(4)).sum() - true["severity"]), "tau2": spread_s}]
    pool = bc._draw(r, cuts, max(NS), rng)
    for n in NS:
        x = pool[:n]
        rl = np.array([bc.polychoric(x[:, i], x[:, j]) for i, j in zip(*up)])
        p_check = np.nan
        if n <= 100:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p_check = bc.check(x, donors[:6], 200, rep).p_value
        s = x.sum(1).mean() - true["severity"]
        out += [{**meta, "part": "correlations", "source": "local", "size": n, "sq": np.nanmean((rl - r[up]) ** 2), "abs": np.nanmean(np.abs(rl - r[up])), "tau2": spread_r, "p_check": p_check},
                {**meta, "part": "severity", "source": "local", "size": n, "sq": s ** 2, "abs": abs(s), "tau2": spread_s, "single_var": pool.sum(1).var(ddof=1)}]
    return out


def simulate(reps, jobs):
    RES.mkdir(parents=True, exist_ok=True)
    for name in STRUCTURES:
        t0, todo = time.time(), [(name, lv, rep) for lv in range(len(LEVELS)) for rep in range(reps if name != "20 items" else max(reps // 3, 1))]
        d = pd.DataFrame(sum(Parallel(jobs)(delayed(one_run)(*t) for t in todo), []))
        d.to_csv(RES / f"simulation_{list(STRUCTURES).index(name)}.csv", index=False)
        print(f"{name}: {len(todo)} runs, {time.time() - t0:.0f} s", flush=True)
    summarise()


def summarise():
    d = pd.concat([pd.read_csv(f) for f in sorted(RES.glob("simulation_*.csv"))])
    rows = []
    for (name, part, lv), g in d.groupby(["structure", "part", "level"]):
        loc, bor = g[g.source == "local"], g[g.source == "borrowed"]
        # absolute errors, as in the article; squared errors are dominated by a few extreme correlations in small samples
        a = (np.sqrt(loc["size"]) * loc["abs"]).mean()
        v = (a / MAD) ** 2
        tau2 = g.drop_duplicates("rep").tau2.mean()
        s2 = v / DONOR_N
        for k in KS:
            b = bor[bor["size"] == k]
            wins = b.set_index("rep")["abs"] < loc[loc["size"] == 25].set_index("rep")["abs"]
            rows.append({"structure": name, "part": part, "level": lv, "donors": k, "tau": np.sqrt(tau2), "ratio": np.sqrt(tau2 / v), "predicted_n": break_even(v, tau2, k, s2),
                         "simulated_n": (a / b["abs"].mean()) ** 2, "borrowed_better_than_25": wins.mean()})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "simulation_summary.csv", index=False)
    print(out.round(3).to_string(index=False))
    # check(): how often it warns, split by whether the borrowed correlations were in fact worse than the local ones
    c = d[(d.part == "correlations") & (d.source == "local") & d.p_check.notna()].copy()
    b = d[(d.part == "correlations") & (d.source == "borrowed") & (d["size"] == 6)].set_index(["structure", "level", "rep"])["abs"]
    c["worse"] = b.reindex(pd.MultiIndex.from_frame(c[["structure", "level", "rep"]])).to_numpy() > c["abs"].to_numpy()
    q = c.assign(warned=c.p_check < .05).groupby(["size", "level"]).agg(warned=("warned", "mean"), borrowed_worse=("worse", "mean"), runs=("warned", "size"))
    w = c.assign(warned=c.p_check < .05).groupby(["size", "worse"]).warned.agg(["mean", "size"])
    q.to_csv(RES / "check_by_level.csv")
    w.to_csv(RES / "check_by_outcome.csv")
    print(q.round(3).to_string(), "\n", w.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["real", "simulate", "summarise"])
    ap.add_argument("--reps", type=int, default=150)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    {"real": real, "simulate": lambda: simulate(args.reps, args.jobs), "summarise": summarise}[args.step]()
