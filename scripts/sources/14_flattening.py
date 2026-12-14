# Do LLM respondents keep the differences between real samples? Usage: 14_flattening.py --run diagnosis
# slope: OLS of the LLM sample mean on the real sample mean (1 = kept, < 1 = flattened, 0 = no signal).
import argparse

import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import RESULTS
from scipy import stats

from phqsources import distance
from phqsources.data import ITEMS, SAMPLES, load_sample
from phqsources.llm import samples

OUTCOMES = {"total_mean": lambda x: x.sum(1).mean(), "phq_ge10": lambda x: (x.sum(1) >= 10).mean(),
            **{f"{q}_mean": (lambda x, j=j: x[:, j].mean()) for j, q in enumerate(ITEMS)},
            "q9_endorsed": lambda x: (x[:, 8] > 0).mean()}


def across(real, syn):
    # How the sample-level values of one outcome line up across samples.
    if np.ptp(syn) == 0:
        return {"slope": 0.0, "sd_ratio": 0.0, "spearman": np.nan}
    return {"slope": np.polyfit(real, syn, 1)[0], "sd_ratio": np.std(syn) / np.std(real),
            "spearman": stats.spearmanr(real, syn)[0]}


def flattening(real, syn, n_boot, seed=0):
    # Percentile CIs resample respondents within samples; the set of samples is fixed.
    rng = np.random.default_rng(seed)
    pops = list(real)
    draw = lambda d: {p: d[p][rng.integers(0, len(d[p]), len(d[p]))] for p in pops}
    boots = [(draw(real), draw(syn)) for _ in range(n_boot)]
    rows = []
    for name, f in OUTCOMES.items():
        at = lambda r, s: across(np.array([f(r[p]) for p in pops]), np.array([f(s[p]) for p in pops]))
        est, bs = at(real, syn), pd.DataFrame([at(r, s) for r, s in boots])
        lo, hi = bs["slope"].quantile([0.025, 0.975])
        rows.append({"outcome": name, **est, "slope_lo": lo, "slope_hi": hi})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="diagnosis")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    df, status = samples.load_run(RESULTS / "llm_raw" / args.run)
    real = {p: load_sample(p)[ITEMS].to_numpy() for p in SAMPLES if p in set(df.population)}
    sets = {}
    for model, arm, pop, rep, _, final, _ in samples.groups(df, status):
        x = final.loc[final.status == "ok", ITEMS].to_numpy().astype(int)
        sets.setdefault(f"{model} {arm} r{rep}", {})[pop] = x
    # reference: real subsamples of the same size, so the sampling noise at this n is visible
    rng = np.random.default_rng(0)
    n = int(np.median([len(x) for s in sets.values() for x in s.values()]))
    sets[f"real subsample (n={n})"] = {p: x[rng.choice(len(x), min(n, len(x)), replace=False)] for p, x in real.items()}

    per, flat = [], []
    for name, syn in sets.items():
        missing = set(real) - set(syn)
        if missing:
            print(f"skipping {name}: no valid answers for {sorted(missing)}")
            continue
        for p in real:
            per.append({"generator": name, "sample": p, "n_real": len(real[p]), "n_syn": len(syn[p]),
                        **{f"real_{k}": f(real[p]) for k, f in OUTCOMES.items()},
                        **{f"syn_{k}": f(syn[p]) for k, f in OUTCOMES.items()},
                        "c2st_auc": distance.c2st_auc(real[p], syn[p])})
        flat.append(flattening(real, syn, args.n_boot).assign(generator=name))
    per, flat = pd.DataFrame(per), pd.concat(flat)
    per.to_csv(RESULTS / f"flattening_{args.run}_samples.csv", index=False)
    flat.to_csv(RESULTS / f"flattening_{args.run}.csv", index=False)
    with pd.option_context("display.width", 220, "display.float_format", "{:.2f}".format):
        print(per[["generator", "sample", "n_syn", "real_total_mean", "syn_total_mean", "real_phq_ge10", "syn_phq_ge10",
                   "real_q9_endorsed", "syn_q9_endorsed", "c2st_auc"]].to_string(index=False))
        print()
        print(flat[["generator", "outcome", "slope", "slope_lo", "slope_hi", "sd_ratio", "spearman"]].to_string(index=False))
