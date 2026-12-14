# Framework table: each part of PHQ-9 data (correlations, severity, item 9) x each source
# (LLM simulated, LLM asked, other samples, n local respondents). CPU only.
# Usage: 20_component_sources.py --run decisive --draws 200
import argparse
import importlib
import warnings

import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import RESULTS
from scipy import stats

from phqsources import distance
from phqsources.baselines import GaussianCopula, _nearest_correlation
from phqsources.data import ITEMS, SAMPLES, load_sample
from phqsources.fidelity import polychoric

borrow = importlib.import_module("19_borrow_or_measure")
tests = importlib.import_module("15_decisive_tests")
local = importlib.import_module("16_local_vs_llm")
SIZES = [5, 10, 25, 50, 100, 200]
R_DRAWS = 20  # correlation fits are slow
IU = np.triu_indices(9, 1)


def pairwise(x):
    # Polychoric correlations; NaN where an item never varies.
    r = np.eye(9)
    for i, j in zip(*IU):
        r[i, j] = r[j, i] = polychoric(x[:, i], x[:, j])
    return r


def pct10(r, tau, total, seed=0):
    # Share with total >= 10 implied by a mean total, with borrowed correlations and item profile.
    z = borrow.generate(r, borrow.shifted(tau, np.clip(total, .3, 26)), 20000, seed)
    return 100 * (z.sum(1) >= 10).mean()


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="decisive")
    ap.add_argument("--draws", type=int, default=200)
    args = ap.parse_args()
    names = list(SAMPLES)
    real = {s: load_sample(s)[ITEMS].to_numpy().astype(int) for s in names}
    fit = {s: GaussianCopula(x) for s, x in real.items()}
    sim = local.simulated(args.run)
    _, ask = tests.read(args.run)
    models = sorted({m for m, _ in sim})
    llm_r = {m: pairwise(np.vstack([z for (k, _), z in sim.items() if k == m])) for m in models}
    rows = []

    def add(part, source, sample, error, **extra):
        rows.append({"part": part, "source": source, "sample": sample, "error": error, **extra})

    for s in names:
        x = real[s]
        donors = [f for p, f in fit.items() if borrow.COUNTRY.get(p, p) != borrow.COUNTRY.get(s, s)]
        r0 = np.mean([f.r for f in donors], axis=0)
        p0 = np.mean([borrow.probs(f.tau) for f in donors], axis=0)
        t0 = stats.norm.ppf(np.cumsum(p0, 1)[:, :-1])
        rt, total, q9 = fit[s].r, x.sum(1).mean(), 100 * (x[:, 8] > 0).mean()
        hi = 100 * (x.sum(1) >= 10).mean()
        ev = x[np.random.default_rng(0).permutation(len(x))[:1000]]
        c2st = lambda r: np.mean([distance.c2st_auc(ev, borrow.generate(_nearest_correlation(r), fit[s].tau, 400, k), k)
                                  for k in range(5)])  # true margins, so only the correlations differ

        add("correlations", "none (independent)", s, np.abs(rt[IU]).mean(), c2st=c2st(np.eye(9)))
        add("correlations", "other samples", s, np.abs(r0 - rt)[IU].mean(), c2st=c2st(r0))
        for m in models:
            r, miss = llm_r[m], np.isnan(llm_r[m])
            add("correlations", f"simulated {m}", s, np.nanmean(np.abs(r - rt)[IU]),
                c2st=c2st(np.where(miss, r0, r)), undefined_pairs=int(miss[IU].sum()))
        add("severity", "other samples", s, abs((p0 * np.arange(4)).sum() - total), pct10=abs(pct10(r0, t0, (p0 * np.arange(4)).sum()) - hi))
        add("item 9", "other samples", s, abs(100 * (1 - p0[8, 0]) - q9))
        lev9 = lambda t: 100 * (1 - borrow.probs(borrow.shifted(t0, np.clip(t, .3, 26)))[8, 0])
        add("item 9", "predicted from true local mean", s, abs(lev9(total) - q9))
        for m in models:
            z, a = sim[(m, s)], ask[(ask.model == m) & (ask.cell == s) & ask.ok]
            for src, t, i9 in ((f"simulated {m}", z.sum(1).mean(), 100 * (z[:, 8] > 0).mean()),
                               (f"asked {m}", a.mean_total.mean(), a.pct_item9_any.mean())):
                add("severity", src, s, abs(t - total), pct10=abs(pct10(r0, t0, t) - hi))
                add("item 9", src, s, abs(i9 - q9))
        for n in SIZES:
            rng = np.random.default_rng(n)
            for d in range(args.draws):
                cal = x[rng.choice(len(x), n, replace=False)]
                add("severity", f"local n={n}", s, abs(cal.sum(1).mean() - total),
                    pct10=abs(pct10(r0, t0, cal.sum(1).mean(), d) - hi) if d < R_DRAWS else np.nan)
                add("item 9", f"local n={n}", s, abs(100 * (cal[:, 8] > 0).mean() - q9))
                if d < R_DRAWS and n >= 25:
                    r = pairwise(cal)
                    ok = ~np.isnan(r)
                    add("correlations", f"local n={n}", s, np.abs(r - rt)[IU][ok[IU]].mean(),
                        c2st=distance.c2st_auc(ev, borrow.generate(_nearest_correlation(np.where(ok, r, r0)), fit[s].tau, 400, d), d),
                        undefined_pairs=int((~ok)[IU].sum()))
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS / f"component_sources_{args.run}.csv", index=False)
    with pd.option_context("display.width", 220, "display.float_format", "{:.2f}".format):
        for part, extra in (("correlations", ["c2st", "undefined_pairs"]), ("severity", ["pct10"]), ("item 9", [])):
            g = t[t.part == part]
            w = g.pivot_table(index="source", columns="sample", values="error", sort=False)[names]
            w["mean"] = w.mean(axis=1)
            for e in extra:
                w[e] = g.groupby(["source", "sample"])[e].mean().groupby("source").mean()
            print(f"\n{part}: absolute error\n" + w.to_string())
