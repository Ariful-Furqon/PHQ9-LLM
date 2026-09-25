# RQ3: a non-leaky screening task (PHQ-9 >= 10 from PHQ-2 + age + sex).
#
# Internal nested CV on each dataset, transfer from each synthetic dataset to real
# data, the standard PHQ-2 rule as clinical baseline, and calibration of
# transferred risk estimates.
#
# Outputs
#   results/table4_screening_internal.csv   nested CV per dataset
#   results/table5_screening_transfer.csv   synthetic -> real
#   results/table6_phq2_rule.csv            PHQ-2 >= 3 baseline
#   results/table7_calibration.csv          unweighted LR risk calibration on real data
#   figures/fig5_transfer.png
import pandas as pd

from _common import FIGURES, REAL, RESULTS, SYNTHETIC, load_all
from phqaudit import plots
from phqaudit.data import phq_binary
from phqaudit.modeling import (calibration_stats, nested_cv, out_of_fold_risk, phq2_rule,
                               transfer, transferred_risk)


def main():
    data = load_all()
    real = data[REAL]
    y = phq_binary(real)

    t4 = pd.concat([nested_cv(df).assign(dataset=name) for name, df in data.items()])
    t4.to_csv(RESULTS / "table4_screening_internal.csv", index=False)

    t5 = pd.concat([transfer(data[src], real)[0].assign(train=src, test=REAL) for src in SYNTHETIC])
    t5.to_csv(RESULTS / "table5_screening_transfer.csv", index=False)

    t6 = pd.DataFrame([{"dataset": n, **phq2_rule(d)} for n, d in data.items()])
    t6.to_csv(RESULTS / "table6_phq2_rule.csv", index=False)

    risk = {f"Trained on {REAL} (out-of-fold)": out_of_fold_risk(real),
            **{f"Trained on {src}": transferred_risk(data[src], real) for src in SYNTHETIC}}
    t7 = pd.DataFrame([{"model": k, **calibration_stats(y, p)} for k, p in risk.items()])
    t7.to_csv(RESULTS / "table7_calibration.csv", index=False)

    color, marker = plots.STYLE[REAL]
    curves = {"Trained on real data (out-of-fold)":
              (risk[f"Trained on {REAL} (out-of-fold)"], color, "-", marker)}
    for src, ls in zip(SYNTHETIC, ("--", "-.", (0, (5, 1, 1, 1, 1, 1)))):
        color, marker = plots.STYLE[src]
        curves[f"Trained on {src.split(' (')[0]}"] = (risk[f"Trained on {src}"], color, ls, marker)
    curves["PHQ-2 sum score"] = ((real["q1"] + real["q2"]).to_numpy(float), plots.MUTED, ":", None)
    plots.transfer_figure(y, curves, FIGURES / "fig5_transfer.png")

    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.precision", 3):
        for title, t in (("Table 4: internal nested CV", t4), ("Table 5: transfer", t5),
                         ("Table 6: PHQ-2 rule", t6), ("Table 7: calibration", t7)):
            print(f"\n=== {title} ===\n{t}")


if __name__ == "__main__":
    main()
