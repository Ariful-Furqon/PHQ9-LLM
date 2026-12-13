# Small target sample: rebuild the KG population tables from n real target respondents, then compare
# A8 (LLM + that KG) with generators fitted to the same n. Usage:
#   13_small_sample.py build --population Bangladesh --sizes 50 100 200
#   11_generate_forced.py --run small_Bangladesh_n50 --kg kg_cal/Bangladesh_n50 --populations Bangladesh --arms A8 ...
#   13_small_sample.py evaluate --population Bangladesh --sizes 50 100 200
import argparse
import json

import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import RESULTS

from phqaudit import distance
from phqaudit.baselines import GaussianCopula, PartialSumChain
from phqaudit.data import ITEMS, NHANES_EXTRA, load_external, load_nhanes
from phqaudit.kg import build
from phqaudit.llm import samples

MIN_N, SHRINK = 5, 10.0  # small-sample table settings: cells from 5 respondents, 10 pseudo-counts
KEYS = ["c2st_auc", "matched_sep_auc", "variation_ratio", "residual_corr_similarity", "total_wasserstein", "item_tvd"]


def split(population, sizes, seed):
    # Nested calibration sets (50 in 100 in 200); the evaluation set is everyone outside the largest.
    real = load_external(population)
    perm = np.random.default_rng(seed).permutation(len(real))
    cal = {n: perm[:n].tolist() for n in sizes}
    return real, cal, perm[max(sizes):].tolist()


def summary(x):
    return {"total_mean": float(x.sum(1).mean()), "q9_endorsed": float((x[:, 8] > 0).mean())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build", "evaluate"])
    ap.add_argument("--population", default="Bangladesh")
    ap.add_argument("--sizes", nargs="+", type=int, default=[50, 100, 200])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-syn", type=int, default=200)
    args = ap.parse_args()
    pop = args.population
    real, cal, holdout = split(pop, args.sizes, args.seed)

    if args.step == "build":
        for n in args.sizes:
            g = build.build_graph(real.iloc[cal[n]], min_n=MIN_N, shrink=SHRINK)
            g.graph["calibration"] = {"population": pop, "n": n, "seed": args.seed}
            h = build.save(g, RESULTS / "kg_cal" / f"{pop}_n{n}")
            print(f"{pop} n={n}: KG {h} -> results/kg_cal/{pop}_n{n}")
        (RESULTS / "kg_cal" / f"{pop}_split.json").write_text(json.dumps({"cal": cal, "holdout": holdout}))
        raise SystemExit

    ev = real.iloc[holdout][ITEMS].to_numpy()
    rows = []

    def add(name, n, x, kind):
        rows.append({"generator": name, "n_cal": n, "kind": kind, "n_syn": len(x),
                     **summary(x), **{k: v for k, v in distance.compare(ev, x).items() if k in KEYS}})

    source = load_nhanes(cycles=NHANES_EXTRA, with_sleep=False)[ITEMS].to_numpy()
    add("B4 from NHANES", 0, PartialSumChain(source).sample(args.n_syn, seed=1), "no target data")
    for n in args.sizes:
        x = real.iloc[cal[n]][ITEMS].to_numpy()
        boot = x[np.random.default_rng(1).integers(0, n, args.n_syn)]
        add("real calibration rows, resampled", n, boot, "target sample")
        add("B1 copula", n, GaussianCopula(x).sample(args.n_syn, seed=1), "target sample")
        add("B4 (KG tables, no LLM)", n, PartialSumChain(x, min_n=MIN_N, shrink=SHRINK).sample(args.n_syn, seed=1),
            "target sample")
    # LLM runs: A8 with the NHANES KG (transfer run) and with each calibration KG
    runs = [("transfer", 0)] + [(f"small_{pop}_n{n}", n) for n in args.sizes]
    for run, n in runs:
        raw = RESULTS / "llm_raw" / run
        if not raw.exists():
            continue
        df, status = samples.load_run(raw)
        for model, arm, p, rep, _, final, _ in samples.groups(df[df.population == pop], status):
            if not arm.startswith("A8"):
                continue
            ok = final[final.status == "ok"]
            add(f"{arm} ({'NHANES KG' if n == 0 else 'target KG'})", n, ok[ITEMS].to_numpy().astype(int),
                "no target data" if n == 0 else "target sample + LLM")

    out = pd.DataFrame(rows)
    path = RESULTS / f"small_sample_{pop}.csv"
    out.to_csv(path, index=False)
    with pd.option_context("display.width", 220, "display.float_format", "{:.2f}".format):
        print(f"{pop}: evaluation n = {len(ev)}, real total mean {ev.sum(1).mean():.2f}, "
              f"q9>=1 {(ev[:, 8] > 0).mean():.2f}\n")
        print(out.pivot_table(index="generator", columns="n_cal", values="c2st_auc", sort=False).to_string())
        print()
        print(out[["generator", "n_cal"] + ["total_mean", "q9_endorsed"] + KEYS].to_string(index=False))
    print(f"\nSaved {path}")
