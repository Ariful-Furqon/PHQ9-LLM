# Which parts of PHQ-9 data can be borrowed from other samples, and which need local data? CPU only.
# Parts: correlations (R), overall level (one shift of all thresholds), item 9 margin, all item margins.
# Usage: 19_borrow_or_measure.py --draws 20
import argparse
from types import SimpleNamespace

import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import RESULTS
from joblib import Parallel, delayed
from scipy import optimize, stats

from phqsources import distance
from phqsources.baselines import GaussianCopula
from phqsources.data import ITEMS, SAMPLES, load_sample

SIZES = [10, 25, 50, 100, 0]  # 0 = half of the sample, close to no sampling error
PRIOR, N_SYN = 10, 400
COUNTRY = {"Bangladesh2": "Bangladesh"}  # never borrow from the same country


def probs(tau):
    c = np.column_stack([np.zeros(len(tau)), stats.norm.cdf(tau), np.ones(len(tau))])
    return np.diff(c, axis=1)


def margins(x, prior):
    p = np.array([np.bincount(x[:, j], minlength=4) for j in range(9)])
    p = (p + PRIOR * prior) / (len(x) + PRIOR)
    return stats.norm.ppf(np.clip(np.cumsum(p, 1)[:, :-1], 1e-6, 1 - 1e-6))


def shifted(tau, mean_total):
    mean = lambda d: (probs(tau - d) * np.arange(4)).sum() - mean_total
    return tau - optimize.brentq(mean, -6, 6)


def generate(r, tau, n, seed):
    return GaussianCopula.sample(SimpleNamespace(r=r, tau=tau), n, seed)


def one(pop, n, seed, real, fitted):
    rng = np.random.default_rng(1000 + seed)
    x = real[pop]
    perm = rng.permutation(len(x))
    half = len(x) // 2
    cal, ev = x[perm[:n or half]], x[perm[half:]][:1000]
    donors = [f for p, f in fitted.items() if COUNTRY.get(p, p) != COUNTRY.get(pop, pop)]
    r0 = np.mean([f.r for f in donors], axis=0)
    p0 = np.mean([probs(f.tau) for f in donors], axis=0)
    t0 = stats.norm.ppf(np.cumsum(p0, 1)[:, :-1])
    w = len(cal) / (len(cal) + PRIOR)
    level = shifted(t0, w * cal.sum(1).mean() + (1 - w) * (p0 * np.arange(4)).sum())
    local = margins(cal, p0)
    level9 = level.copy()
    level9[8] = local[8]
    gens = {"borrow everything": (r0, t0), "measure level only": (r0, level), "measure level + item 9": (r0, level9),
            "measure all item margins": (r0, local), "measure margins, no correlations": (np.eye(9), local)}
    try:
        r1 = GaussianCopula(cal).r
        gens["measure everything"] = (r1, local)
        gens["measure correlations only"] = (r1, t0)
    except Exception:
        pass  # too few distinct answers for correlations
    hi = x.sum(1) >= 10
    out = []
    for name, z in [(k, generate(r, t, N_SYN, seed)) for k, (r, t) in gens.items()]:
        out.append({"sample": pop, "n_local": n, "seed": seed, "generator": name, "c2st_auc": distance.c2st_auc(ev, z, seed),
                    "total_error": abs(z.sum(1).mean() - x.sum(1).mean()),
                    "pct10_error": 100 * abs((z.sum(1) >= 10).mean() - hi.mean()),
                    "item9_error": 100 * abs((z[:, 8] > 0).mean() - (x[:, 8] > 0).mean())})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    real = {s: load_sample(s)[ITEMS].to_numpy().astype(int) for s in SAMPLES}
    fitted = {s: GaussianCopula(x) for s, x in real.items()}
    iu = np.triu_indices(9, 1)
    names = list(SAMPLES)
    cor = pd.DataFrame({s: fitted[s].r[iu] for s in names})
    print("mean inter-item correlation\n" + cor.mean().round(2).to_string())
    print("\nmean absolute difference between samples' correlations\n"
          + pd.DataFrame([[np.abs(cor[a] - cor[b]).mean() for b in names] for a in names], names, names).round(2).to_string())
    res = Parallel(n_jobs=args.jobs)(delayed(one)(p, n, s, real, fitted) for p in names for n in SIZES for s in range(args.draws))
    d = pd.DataFrame(sum(res, []))
    d.to_csv(RESULTS / "borrow_or_measure.csv", index=False)
    for k in ("c2st_auc", "total_error", "pct10_error", "item9_error"):
        print(f"\n{k} (mean over samples; n_local 0 = half the sample)\n"
              + d.pivot_table(index="generator", columns="n_local", values=k, sort=False).round(2).to_string())
    big = d[d.n_local == 0]
    for k in ("c2st_auc", "item9_error"):
        print(f"\n{k}, half the sample, by sample\n"
              + big.pivot_table(index="generator", columns="sample", values=k, sort=False)[names].round(2).to_string())
