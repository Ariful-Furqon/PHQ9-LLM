# Choose alpha for arm A8 on held-out NHANES 2015-2016, before any evaluation data is seen.
# Steps: 06_build_kg.py --dev; 11_generate_forced.py --run alpha_select --kg kg_dev --populations NHANES-val
#        --arms A1F A8 --alphas 0.25 0.5 0.75; then this script.
import argparse
import json

import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import RESULTS

from phqsources import distance
from phqsources.baselines import PartialSumChain
from phqsources.data import ITEMS, NHANES_DEV, NHANES_VAL, load_nhanes
from phqsources.llm import samples

POP = "NHANES-val"
KEYS = ["c2st_auc", "matched_sep_auc", "variation_ratio", "residual_corr_similarity", "total_wasserstein", "item_tvd"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="alpha_select")
    ap.add_argument("--metric", default="c2st_auc", help="lower is better")
    args = ap.parse_args()
    df, status = samples.load_run(RESULTS / "llm_raw" / args.run)
    real = load_nhanes(cycles=NHANES_VAL)[ITEMS].to_numpy()
    rows = []
    for model, arm, _, rep, _, final, _ in samples.groups(df[df.population == POP], status):
        ok = final[final.status == "ok"]
        alpha = 1.0 if arm == "A1F" else float(arm.split("a=")[1]) if arm.startswith("A8") else None
        if alpha is None:
            continue
        rows.append({"model": model, "arm": arm, "alpha": alpha, "rep": rep,
                     **{k: v for k, v in distance.compare(real, ok[ITEMS].to_numpy().astype(int)).items() if k in KEYS}})
    n = int(np.median([len(g) for *_, g, _ in samples.groups(df[df.population == POP], status)]))
    b4 = PartialSumChain(load_nhanes(cycles=NHANES_DEV, with_sleep=False)[ITEMS].to_numpy()).sample(n, seed=1)
    rows.append({"model": "none", "arm": "B4", "alpha": 0.0, "rep": 0,
                 **{k: v for k, v in distance.compare(real, b4).items() if k in KEYS}})

    out = pd.DataFrame(rows).groupby(["model", "alpha", "arm"], as_index=False)[KEYS].mean().sort_values(["model", "alpha"])
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(out.to_string(index=False))
    llm = out[out.model != "none"]
    best = {m: float(g.loc[g[args.metric].idxmin(), "alpha"]) for m, g in llm.groupby("model")}
    path = RESULTS / f"alpha_selection_{args.run}.json"
    path.write_text(json.dumps({"metric": args.metric, "selected_alpha": best, "n_val_real": len(real),
                                "table": out.to_dict("records")}, indent=1))
    print(f"\nselected alpha ({args.metric}): {best}\nSaved {path}")
