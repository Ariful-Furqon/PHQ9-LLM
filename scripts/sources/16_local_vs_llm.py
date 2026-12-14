# K1: how many local respondents does it take to beat LLM-simulated respondents? CPU only.
# Uses the persona-only simulations from 15_decisive_tests.py. Usage: 16_local_vs_llm.py --run decisive --draws 20
import argparse
import json

import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import RESULTS
from joblib import Parallel, delayed
from scipy import stats

from phqsources import distance
from phqsources.baselines import GaussianCopula
from phqsources.data import ITEMS, SAMPLES, load_sample
from phqsources.llm import parse, providers

SIZES = [10, 25, 50, 100, 200]
N_SYN = 100  # same size for every generator, because C2ST depends on it
PRIOR = 10   # pseudo-respondents given to the pooled margins


def simulated(run):
    rows = []
    for f in sorted((RESULTS / "llm_raw" / run).glob("*.jsonl")):
        for line in providers.read_cache(f):
            if line["test"] == "simulate":
                scores, status = parse.parse_items(line["response"])
                if status == "ok":
                    rows.append({"model": line["model"], "cell": line["cell"], **scores})
    return {k: g[ITEMS].to_numpy().astype(int) for k, g in pd.DataFrame(rows).groupby(["model", "cell"])}


def counts(x):
    return np.array([np.bincount(x[:, j], minlength=4) for j in range(x.shape[1])])


def borrowed_copula(cal, pool):
    # Correlations from the other samples, margins from the local sample shrunk to the pooled margins.
    g = GaussianCopula(pool)
    p = (counts(cal) + PRIOR * counts(pool) / len(pool)) / (len(cal) + PRIOR)
    g.tau = stats.norm.ppf(np.clip(np.cumsum(p, 1)[:, :-1], 1e-6, 1 - 1e-6))
    return g


def one_draw(pop, seed, real, llm):
    rng = np.random.default_rng(1000 + seed)
    x = real[pop]
    perm = rng.permutation(len(x))
    rest = x[perm[max(SIZES):]]
    ref, ev = rest[:N_SYN], rest[N_SYN:][:800]
    out = []

    def add(name, n, z):
        out.append({"sample": pop, "seed": seed, "generator": name, "n_local": n,
                    "c2st_auc": np.nan if z is None else distance.c2st_auc(ev, z, seed),
                    "total_error": np.nan if z is None else abs(z.sum(1).mean() - x.sum(1).mean()),
                    "item9_error_pp": np.nan if z is None else 100 * abs((z[:, 8] > 0).mean() - (x[:, 8] > 0).mean())})

    add("real respondents", 0, ref)
    pool = np.vstack([y[rng.choice(len(y), 300, replace=False)] for p, y in real.items() if p != pop])
    add("other samples pooled", 0, pool[rng.choice(len(pool), N_SYN, replace=False)])
    for (model, cell), z in llm.items():
        if cell == pop:
            add(model, 0, z)
    for n in SIZES:
        cal = x[perm[:n]]
        try:
            z = GaussianCopula(cal).sample(N_SYN, seed)
        except Exception:
            z = None  # too few distinct answers to estimate correlations
        add("local copula", n, z)
        add("local copula, borrowed correlations", n, borrowed_copula(cal, pool).sample(N_SYN, seed))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="decisive")
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=10)
    args = ap.parse_args()
    names = list(SAMPLES)
    real = {s: load_sample(s)[ITEMS].to_numpy().astype(int) for s in names}
    llm = simulated(args.run)
    res = Parallel(n_jobs=args.jobs)(delayed(one_draw)(p, s, real, llm) for p in names for s in range(args.draws))
    d = pd.DataFrame(sum(res, []))
    path = RESULTS / f"local_vs_llm_{args.run}.csv"
    d.to_csv(path, index=False)
    with pd.option_context("display.width", 220, "display.float_format", "{:.2f}".format):
        for k in ["c2st_auc", "total_error", "item9_error_pp"]:
            t = d.pivot_table(index=["generator", "n_local"], columns="sample", values=k, sort=False)[names]
            print(f"\n{k}\n" + t.assign(mean=t.mean(axis=1)).to_string())
    failed = d[d.c2st_auc.isna()].groupby(["generator", "n_local"]).size()
    print(f"\nfailed fits (of {args.draws * len(names)}): {json.dumps({str(k): int(v) for k, v in failed.items()})}")
    print(f"Saved {path}")
