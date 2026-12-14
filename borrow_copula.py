# Simulate item-level questionnaire data for a population with a small local sample.
# The correlations between items come from samples of other populations (donors), the item margins mainly from the local sample.
# Needs only numpy, pandas, and scipy, so this file can be copied into any project.
#
#   from borrow_copula import summarize, simulate, check
#   donors = [summarize(df1[items]), summarize(df2[items])]   # or load_donors("examples/phq9_donors.json")
#   print(check(local[items], donors))
#   data = simulate(local[items], donors, n=500, seed=1)
#
# Terminal: python borrow_copula.py local.csv --donors examples/phq9_donors.json --n 500 --out simulated.csv
#
# Answers must be whole numbers from 0 to levels-1 (PHQ-9: 0-3), with the items in the same order in every sample.
# The output is synthetic. Report means and item percentages from the local sample itself, not from the simulated data.
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats


def _clean(x, levels):
    x = pd.DataFrame(x).apply(pd.to_numeric, errors="coerce")
    complete = x.notna().all(axis=1)
    if not complete.all():
        warnings.warn(f"{int((~complete).sum())} rows with a missing or non-numeric answer were left out")
    x = x[complete].to_numpy()
    if len(x) == 0:
        raise ValueError("no complete rows")
    if not np.isin(x, np.arange(levels)).all():
        raise ValueError(f"answers must be whole numbers from 0 to {levels - 1}")
    return x.astype(int)


def _proportions(x, levels):
    return np.array([np.bincount(col, minlength=levels) for col in x.T]) / len(x)


def _cuts(p):
    # thresholds of the latent normal variable, one row per item
    return stats.norm.ppf(np.clip(np.cumsum(p, axis=1)[:, :-1], 1e-6, 1 - 1e-6))


def _valid_correlation(r):
    # closest usable correlation matrix: no negative eigenvalues, ones on the diagonal
    w, v = np.linalg.eigh((r + r.T) / 2)
    r = v @ np.diag(np.clip(w, 1e-6, None)) @ v.T
    d = np.sqrt(np.diag(r))
    return r / np.outer(d, d)


def polychoric(a, b):
    # two-step maximum likelihood: thresholds from the margins, then the correlation
    table = pd.crosstab(a, b).to_numpy()
    if min(table.shape) < 2:
        return np.nan
    edges = lambda m: np.r_[-8, stats.norm.ppf(np.cumsum(m)[:-1] / m.sum()), 8]
    ta, tb = edges(table.sum(1)), edges(table.sum(0))
    grid = np.array([[s, t] for s in ta for t in tb])

    def loss(rho):
        c = stats.multivariate_normal([0, 0], [[1, rho], [rho, 1]]).cdf(grid).reshape(len(ta), len(tb))
        return -(table * np.log(np.clip(np.diff(np.diff(c, axis=0), axis=1), 1e-12, None))).sum()

    return optimize.minimize_scalar(loss, bounds=(-.995, .995), method="bounded", options={"xatol": 1e-4}).x


def summarize(x, levels=4, name=""):
    # What is needed from a donor sample: correlations and answer proportions, no individual answers.
    x = _clean(x, levels)
    k = x.shape[1]
    r = np.eye(k)
    for i in range(k):
        for j in range(i):
            r[i, j] = r[j, i] = polychoric(x[:, i], x[:, j])
    if np.isnan(r).any():
        raise ValueError(f"donor {name!r}: an item has the same answer in every row, so its correlations cannot be estimated")
    return {"name": name, "n": len(x), "r": r.tolist(), "p": _proportions(x, levels).tolist()}


def save_donors(donors, path):
    Path(path).write_text(json.dumps(donors), encoding="utf-8")


def load_donors(path, exclude=()):
    donors = json.loads(Path(path).read_text(encoding="utf-8"))
    unknown = set(exclude) - {d["name"] for d in donors}
    if unknown:
        raise ValueError(f"no donor named {', '.join(sorted(unknown))}; available: {', '.join(d['name'] for d in donors)}")
    return [d for d in donors if d["name"] not in exclude]


def _model(local, donors, donor_weight):
    if not donors:
        raise ValueError("at least one donor sample is needed")
    shapes = {np.shape(d["p"]) for d in donors}
    if len(shapes) != 1:
        raise ValueError("the donors differ in the number of items or answer options")
    k, levels = shapes.pop()
    x = _clean(local, levels)
    if x.shape[1] != k:
        raise ValueError(f"the local sample has {x.shape[1]} items, the donors have {k}")
    prior = np.mean([d["p"] for d in donors], axis=0)
    p = (len(x) * _proportions(x, levels) + donor_weight * prior) / (len(x) + donor_weight)
    return x, _valid_correlation(np.mean([d["r"] for d in donors], axis=0)), p


def _draw(r, cuts, n, rng):
    z = rng.multivariate_normal(np.zeros(len(r)), r, size=n)
    return (z[:, :, None] > cuts[None]).sum(axis=2)


def simulate(local, donors, n=500, donor_weight=10, seed=0):
    # donor_weight: the donor margins count as this many local respondents (10 in the article; 0 = local margins only).
    _, r, p = _model(local, donors, donor_weight)
    names = local.columns if isinstance(local, pd.DataFrame) else [f"item{i + 1}" for i in range(len(p))]
    return pd.DataFrame(_draw(r, _cuts(p), n, np.random.default_rng(seed)), columns=names)


def check(local, donors, draws=500, seed=0):
    # Are the local correlations further from the borrowed ones than chance alone would explain?
    # Compares the mean absolute difference in Spearman correlations with that of random samples of the same size
    # from the simulated population. A small local sample can reveal only large differences.
    # A small p_value means that the populations differ, not that the local correlations are the better estimate.
    x, r, p = _model(local, donors, 0)
    cuts, rng, up = _cuts(p), np.random.default_rng(seed), np.triu_indices(len(p), 1)

    def spearman(z):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.corrcoef(stats.rankdata(z, axis=0), rowvar=False)[up]

    target = spearman(_draw(r, cuts, 20_000, rng))
    gap = lambda z: np.nanmean(np.abs(spearman(z) - target))
    chance = np.array([gap(_draw(r, cuts, len(x), rng)) for _ in range(draws)])
    return pd.Series({"local_respondents": len(x), "difference": gap(x), "expected_by_chance": chance.mean(), "upper_95_by_chance": np.quantile(chance, .95),
                      "p_value": (1 + (chance >= gap(x)).sum()) / (1 + draws)})


def main():
    ap = argparse.ArgumentParser(description="Simulate questionnaire data from a small local sample and borrowed correlations.")
    ap.add_argument("local", help="CSV file with one row per respondent and one column per item")
    ap.add_argument("--donors", required=True, help="JSON file made with save_donors()")
    ap.add_argument("--items", nargs="+", help="item columns in questionnaire order (default: all columns)")
    ap.add_argument("--exclude", nargs="+", default=[], help="donors to leave out, for example those from the same country")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--donor-weight", type=float, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="simulated.csv")
    args = ap.parse_args()
    local = pd.read_csv(args.local)
    local = local[args.items] if args.items else local
    donors = load_donors(args.donors, args.exclude)
    print("Donors:", ", ".join(d["name"] for d in donors))
    print("\nCheck of the borrowed correlations\n" + check(local, donors, seed=args.seed).round(3).to_string())
    simulate(local, donors, args.n, args.donor_weight, args.seed).to_csv(args.out, index=False)
    print(f"\n{args.n} simulated respondents written to {args.out}")


if __name__ == "__main__":
    main()
