# RQ3: a screening task without scoring-rule leakage.
#
# Inputs are the two PHQ-2 items, age and sex. Two targets:
#   primary      PHQ-9 >= 10 (includes the input items: part-whole overlap)
#   sensitivity  items 3-9 sum >= 8 (excludes the inputs; cut-off chosen so the
#                NHANES prevalence matches PHQ-9 >= 10)
# Internal nested CV on each dataset, transfer from each Mendeley version to
# real data (pooled and per NHANES cycle), the PHQ-2 sum as clinical baseline,
# and calibration of transferred risk before and after intercept recalibration.
#
# Outputs
#   results/table4_screening_internal.csv   nested CV per dataset and target
#   results/table5_screening_transfer.csv   Mendeley -> NHANES, pooled and per cycle
#   results/table6_phq2_rule.csv            PHQ-2 sum baseline per dataset and target
#   results/table7_calibration.csv          unweighted LR risk calibration on NHANES
#   results/tableS4_training_bootstrap.csv  transfer AUC over resampled training sets
#                                           (Mendeley v4, sensitivity target)
#   figures/fig5_transfer.png
from functools import partial

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from _common import FIGURES, REAL, RESULTS, SYNTHETIC, V4, load_all
from phqaudit import plots
from phqaudit.data import phq_binary, rest_binary
from phqaudit.modeling import (MODELS, bootstrap_auc_ci, calibration_stats, nested_cv,
                               out_of_fold_risk, phq2_rule, training_bootstrap_auc, transfer,
                               transferred_risk)

REST_CUTOFF = 8
TARGETS = {"PHQ-9 >= 10": phq_binary,
           f"Items 3-9 >= {REST_CUTOFF}": partial(rest_binary, cutoff=REST_CUTOFF)}


def main():
    data = load_all()
    real = data[REAL]
    cycles = {"pooled": np.ones(len(real), bool),
              **{c: (real["cycle"] == c).to_numpy() for c in real["cycle"].unique()}}

    internal, transferred, rules = [], [], []
    for tname, target in TARGETS.items():
        internal += [nested_cv(df, target=target).assign(dataset=name, target=tname)
                     for name, df in data.items()]
        y = target(real)
        for src in SYNTHETIC:
            _, probs = transfer(data[src], real, target=target)
            for model, prob in probs.items():
                for cname, mask in cycles.items():
                    lo, hi = bootstrap_auc_ci(y[mask], prob[mask])
                    transferred.append({"target": tname, "train": src, "test": cname, "model": model,
                                        "auc": roc_auc_score(y[mask], prob[mask]),
                                        "auc_lo": lo, "auc_hi": hi})
        rules += [{"target": tname, "dataset": n, **phq2_rule(d, target=target)} for n, d in data.items()]
        rules += [{"target": tname, "dataset": f"{REAL} {c}",
                   **phq2_rule(real[m], target=target)} for c, m in cycles.items() if c != "pooled"]

    t4 = pd.concat(internal)
    t4.to_csv(RESULTS / "table4_screening_internal.csv", index=False)
    t5 = pd.DataFrame(transferred)
    t5.to_csv(RESULTS / "table5_screening_transfer.csv", index=False)
    t6 = pd.DataFrame(rules)
    t6.to_csv(RESULTS / "table6_phq2_rule.csv", index=False)

    # v4 items carry no signal about each other, so a model trained on v4 ranks
    # real respondents by noise; its single transfer AUC can land far from 0.5.
    v4, rest = data[V4], TARGETS[f"Items 3-9 >= {REST_CUTOFF}"]
    s4 = pd.DataFrame([{"train": V4, "target": f"Items 3-9 >= {REST_CUTOFF}", "model": m,
                        **training_bootstrap_auc(v4, real, m, target=rest)} for m in MODELS])
    s4.to_csv(RESULTS / "tableS4_training_bootstrap.csv", index=False)

    # calibration for the primary target; NHANES model evaluated out-of-fold
    y = phq_binary(real)
    risk = {f"Trained on {REAL} (out-of-fold)": out_of_fold_risk(real),
            **{f"Trained on {src}": transferred_risk(data[src], real) for src in SYNTHETIC}}
    t7 = pd.DataFrame([{"model": k, "test": c, **calibration_stats(y[m], p[m])}
                       for k, p in risk.items() for c, m in cycles.items()])
    t7.to_csv(RESULTS / "table7_calibration.csv", index=False)

    color, marker = plots.STYLE[REAL]
    curves = {"Trained on real data (out-of-fold)":
              (risk[f"Trained on {REAL} (out-of-fold)"], color, "-", marker)}
    for src, ls in zip(SYNTHETIC, ("--", "-.", (0, (5, 1, 1, 1, 1, 1)))):
        color, marker = plots.STYLE[src]
        curves[f"Trained on {src.split(' (')[0]}"] = (risk[f"Trained on {src}"], color, ls, marker)
    curves["PHQ-2 sum score"] = ((real["q1"] + real["q2"]).to_numpy(float), plots.MUTED, ":", None)
    plots.transfer_figure(y, curves, FIGURES / "fig5_transfer.png")

    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 3):
        print("=== Table 4: internal nested CV ===\n", t4[["target", "dataset", "model", "auc", "auc_sd"]])
        print("\n=== Table 5: transfer (logistic regression) ===\n",
              t5[t5["model"] == "Logistic regression"])
        print("\n=== Table 6: PHQ-2 rule ===\n", t6)
        print("\n=== Table 7: calibration ===\n", t7)


if __name__ == "__main__":
    main()
