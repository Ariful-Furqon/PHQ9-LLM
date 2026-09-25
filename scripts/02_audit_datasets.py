# RQ1-RQ2: psychometric fidelity and label/score consistency of every dataset.
#
# Outputs
#   results/table1_fidelity.csv       fidelity statistics and flags
#   results/table2_label_audit.csv    scoring-rule leakage and internal consistency
#   results/tableS2_item_endorsement.csv  share endorsing each item, per dataset
#   results/tableS3_linear_rule_validation.csv  linear-rule check on known rules and random labels
#   figures/fig1_fidelity.png, fig2_interitem_correlations.png, fig3_item_endorsement.png
import numpy as np
import pandas as pd

from _common import FIGURES, REAL, REAL_CYCLES, RESULTS, V3, V4, V5, load_all
from phqaudit import plots
from phqaudit.data import ITEMS, TEXT_ITEMS, load_mendeley, phq_total
from phqaudit.fidelity import fidelity_report
from phqaudit.leakage import audit_labels, label_determinism, scoring_rule


def descriptives(df):
    total = phq_total(df)
    sev = pd.Series(scoring_rule(total)).value_counts(normalize=True).reindex(range(5), fill_value=0)
    return {"total_mean": total.mean(), "total_sd": total.std(ddof=1),
            "item9_any_pct": (df["q9"] > 0).mean() * 100,
            "item9_nearly_every_day_pct": (df["q9"] == 3).mean() * 100,
            "phq_ge10_pct": (total >= 10).mean() * 100,
            **{f"severity{k}_pct": v * 100 for k, v in sev.items()}}


def main():
    data = load_all()
    real = data[REAL]
    frames = {V3: data[V3], V4: data[V4], V5: data[V5],
              **{name: real[real["cycle"] == c] for c, name in REAL_CYCLES.items()},
              REAL: real}

    rows = [{"dataset": name, **fidelity_report(df[ITEMS], sensitive_item=8), **descriptives(df)}
            for name, df in frames.items()]
    t1 = pd.DataFrame(rows)
    t1.to_csv(RESULTS / "table1_fidelity.csv", index=False)
    endorse = pd.DataFrame({name: (df[ITEMS] > 0).mean() * 100 for name, df in frames.items()})
    endorse.to_csv(RESULTS / "tableS2_item_endorsement.csv", index_label="item")
    strata = sorted((c for c in t1.columns if c.startswith("conditional_ratio_rest_")),
                    key=lambda c: int(c.split("_rest_")[1].split("-")[0]))
    conditional = t1.set_index("dataset")[strata].rename(columns=lambda c: c.split("_rest_")[1])
    plots.endorsement_profiles(endorse.drop(columns=REAL), conditional.drop(index=REAL),
                               FIGURES / "fig3_item_endorsement.png")
    plots.fidelity_panels(t1[t1["dataset"] != REAL], FIGURES / "fig1_fidelity.png")
    plots.correlation_heatmaps(
        {f"{name.split(' (')[0]} (n={len(df)})": np.corrcoef(df[ITEMS].to_numpy(float), rowvar=False)
         for name, df in ((V3, data[V3]), (V4, data[V4]), (V5, data[V5]), (REAL, real))},
        FIGURES / "fig2_interitem_correlations.png")

    audit = []
    for v in (1, 2):
        d = load_mendeley(v)
        audit.append({"dataset": f"Mendeley v{v} (synthetic, free text)", "n": len(d),
                      "unique_answers_per_item": "/".join(str(d[t].nunique()) for t in TEXT_ITEMS),
                      **audit_labels(labels=d["label"], stored_score=d["stored_score"],
                                     responses=d[TEXT_ITEMS])})
    audit.append({"dataset": V3, "n": len(data[V3]), **audit_labels(items=data[V3][ITEMS])})
    for name in (V4, V5):
        audit.append({"dataset": name, "n": len(data[name]),
                      **audit_labels(items=data[name][ITEMS], labels=data[name]["label"],
                                     stored_score=data[name]["stored_score"])})
    audit.append({"dataset": REAL, "n": len(real), **audit_labels(items=real[ITEMS])})
    t2 = pd.DataFrame(audit)
    t2.to_csv(RESULTS / "table2_label_audit.csv", index=False)

    # the linear-rule check must recover deterministic non-sum rules and reject random labels
    rng = np.random.default_rng(1)
    validation = []
    for name in (V3, V4, V5, REAL):
        x = frames[name][ITEMS].to_numpy()
        rules = {"weighted sum": np.digitize(x @ np.array([2, 2, 1, 1, 1, 1, 1, 1, 3]), [6, 12, 18, 24]),
                 "reverse-coded subscale": np.digitize(x[:, :4].sum(axis=1) - x[:, 8] + 3, [3, 6, 9]),
                 "random": rng.integers(0, 5, len(x))}
        validation += [{"dataset": name, "labels": k, **label_determinism(x, y)} for k, y in rules.items()]
    pd.DataFrame(validation).to_csv(RESULTS / "tableS3_linear_rule_validation.csv", index=False)

    with pd.option_context("display.width", 220, "display.max_columns", 40, "display.precision", 3):
        print("=== Table 1: fidelity ===\n", t1.set_index("dataset").T)
        print("\n=== Table 2: label audit ===\n", t2.set_index("dataset").T)


if __name__ == "__main__":
    main()
