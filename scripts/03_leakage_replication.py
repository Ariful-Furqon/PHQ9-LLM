# RQ2: replicate the leaky five-class protocol on synthetic and real data.
#
# Outputs
#   results/table3_leakage_replication.csv
#   results/tableS1_linear_item_weights.csv
#   figures/fig4_leakage.png
import pandas as pd

from _common import FIGURES, REAL, RESULTS, V3, V4, V5, load_all
from phqaudit import plots
from phqaudit.data import ITEMS
from phqaudit.modeling import linear_item_weights, replicate_multiclass

CONTEXT = {V3: ["age", "female", "sleep_quality", "stress"],
           V4: ["age", "female"],
           V5: ["age", "female", "sleep_quality", "study_pressure", "financial_pressure"],
           REAL: ["age", "female", "sleep_hours"]}


def main():
    data = load_all()
    rows = []
    for name, df in data.items():
        sets = {"All features (original setup)": ITEMS + CONTEXT[name],
                "PHQ-9 items only": ITEMS,
                "Context only (no PHQ-9 items)": CONTEXT[name]}
        for label, feats in sets.items():
            rows.append({"dataset": name, "features": label, "n_features": len(feats),
                         **replicate_multiclass(df, feats)})
    t3 = pd.DataFrame(rows)
    t3.to_csv(RESULTS / "table3_leakage_replication.csv", index=False)
    plots.leakage_dotplot(t3, FIGURES / "fig4_leakage.png")

    weights = pd.DataFrame({"item": ITEMS, **{n: linear_item_weights(d) for n, d in data.items()}})
    weights.to_csv(RESULTS / "tableS1_linear_item_weights.csv", index=False)

    with pd.option_context("display.width", 220, "display.precision", 3):
        print("=== Table 3: leakage replication ===\n", t3)
        print("\n=== Table S1: relative linear-SVM item weights ===\n", weights)


if __name__ == "__main__":
    main()
