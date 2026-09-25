# Positive and negative controls for the fidelity audit.
#
# Real data that should pass: every NHANES cycle 2005-2023 (ages 18-25) and a
# genuinely high-severity real sample (PHQ-9 >= 10, all cycles pooled).
# Simulated data (n = 682, the size of Mendeley v5; 100 replicates each):
#   uniform         items independent and uniform on 0-3
#   independent     items independent, NHANES marginals
#   flat factor     one latent factor (equicorrelation 0.5), identical item thresholds
#   realistic       Gaussian copula with NHANES polychoric correlations and marginals
#   realistic severe  as realistic, latent mean shifted by +1.5 SD
# For each dataset: fidelity statistics and whether each group of checks flags it.
#
# Outputs
#   results/table8_controls.csv
import numpy as np
import pandas as pd
from scipy import stats

from _common import RESULTS
from phqaudit.data import ITEMS, NHANES_CYCLES, NHANES_EXTRA, load_nhanes, phq_total
from phqaudit.fidelity import THRESHOLDS, CONDITIONAL_RATIO_MAX, fidelity_report, polychoric_matrix

N_SIM, N_REP, SEED = 682, 100, 42


def checks(rep):
    covariance = (rep["alpha"] < THRESHOLDS["alpha"] or rep["mean_interitem_r"] < THRESHOLDS["mean_interitem_r"]
                  or rep["kmo"] < THRESHOLDS["kmo"] or rep["pa_factors"] == 0)
    return {"flag_covariance": covariance,
            "flag_endorsement_cv": rep["endorsement_cv"] < THRESHOLDS["endorsement_cv"],
            "flag_conditional_q9": rep["conditional_sensitive_ratio"] >= CONDITIONAL_RATIO_MAX}


def audit(x):
    rep = fidelity_report(x, n_boot=0, sensitive_item=8, ordinal=False)
    keep = ["alpha", "mean_interitem_r", "kmo", "pa_factors", "endorsement_cv",
            "sensitive_relative", "conditional_sensitive_ratio"]
    return {**{k: rep[k] for k in keep}, **checks(rep)}


def copula(rng, corr, cuts, shift=0.0):
    # Ordinal items from a multivariate normal latent vector cut at item thresholds.
    z = rng.multivariate_normal(np.full(len(corr), shift), corr, size=N_SIM)
    return np.column_stack([np.digitize(z[:, j], cuts[j]) for j in range(len(corr))])


def main():
    rng = np.random.default_rng(SEED)
    real = load_nhanes(cycles={**NHANES_EXTRA, **NHANES_CYCLES}, with_sleep=False)
    x_real = real[ITEMS].to_numpy()

    rows = []
    for cycle, d in real.groupby("cycle"):
        rows.append({"group": "Real: NHANES cycle", "dataset": cycle, "n": len(d),
                     "replicates": 1, **audit(d[ITEMS].to_numpy())})
    severe = real[phq_total(real) >= 10]
    rows.append({"group": "Real: high severity", "dataset": "NHANES 2005-2023, PHQ-9 >= 10",
                 "n": len(severe), "replicates": 1, **audit(severe[ITEMS].to_numpy())})

    # generator parameters estimated from pooled real data
    corr = polychoric_matrix(x_real)
    cum = [np.cumsum([(x_real[:, j] == c).mean() for c in range(4)])[:-1] for j in range(9)]
    cuts = [stats.norm.ppf(np.clip(c, 1e-4, 1 - 1e-4)) for c in cum]
    marg = [np.bincount(x_real[:, j], minlength=4) / len(x_real) for j in range(9)]
    equi = np.full((9, 9), 0.5) + 0.5 * np.eye(9)
    flat_cuts = [stats.norm.ppf([0.40, 0.67, 0.83])] * 9  # ~60% endorsement, like Mendeley v5

    generators = {
        "uniform": lambda: rng.integers(0, 4, size=(N_SIM, 9)),
        "independent": lambda: np.column_stack([rng.choice(4, N_SIM, p=m) for m in marg]),
        "flat factor": lambda: copula(rng, equi, flat_cuts),
        "realistic": lambda: copula(rng, corr, cuts),
        "realistic severe": lambda: copula(rng, corr, cuts, shift=1.5),
    }
    for name, gen in generators.items():
        reps = pd.DataFrame([audit(gen()) for _ in range(N_REP)])
        summary = reps.mean(numeric_only=True).to_dict()
        rows.append({"group": "Simulated", "dataset": name, "n": N_SIM, "replicates": N_REP, **summary})

    t8 = pd.DataFrame(rows)
    t8.to_csv(RESULTS / "table8_controls.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 2):
        print(t8)


if __name__ == "__main__":
    main()
