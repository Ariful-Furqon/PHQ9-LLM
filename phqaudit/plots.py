# Publication figures (600 dpi PNG, 5.2 in wide = the text width of the Springer
# template, so lettering prints at its nominal 7-9 pt). Colour identifies the
# dataset; marker shape repeats it so figures survive greyscale printing and
# colour-vision deficiency.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.metrics import roc_auc_score, roc_curve

from .fidelity import THRESHOLDS

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e6e5e0"
WIDTH, DPI = 5.2, 600
# dataset -> (colour, marker)
STYLE = {
    "Mendeley v3 (synthetic)": ("#eb6834", "o"),
    "Mendeley v4 (synthetic)": ("#1baf7a", "^"),
    "Mendeley v5 (unverified)": ("#eda100", "D"),
    "NHANES 18–25 y (real)": ("#2a78d6", "s"),
    "NHANES 2017–2018 (real)": ("#2a78d6", "s"),
    "NHANES 2021–2023 (real)": ("#2a78d6", "s"),
}


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fidelity_panels(table, path):
    # Dot plot of the covariance checks per dataset: alpha (95% CI), mean
    # inter-item r and KMO. Item-marginal checks are shown in endorsement_profiles.
    rows = table["dataset"].tolist()[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.6), sharey=True, constrained_layout=True)
    specs = [("alpha", "Cronbach's α", (-0.1, 1), [0, 0.4, 0.8]),
             ("mean_interitem_r", "Mean r", (0, 0.6), [0, 0.2, 0.4]),
             ("kmo", "KMO", (0.4, 1), [0.6, 0.8, 1])]
    for ax, (col, title, xlim, ticks) in zip(axes, specs):
        for y, name in enumerate(rows):
            rec = table.set_index("dataset").loc[name]
            color, marker = STYLE[name]
            xerr = None
            if col == "alpha":
                xerr = [[rec["alpha"] - rec["alpha_lo"]], [rec["alpha_hi"] - rec["alpha"]]]
            ax.errorbar(rec[col], y, xerr=xerr, fmt=marker, color=color, markersize=6,
                        elinewidth=1.2, capsize=0)
        ax.axvline(THRESHOLDS[col], color=MUTED, linestyle="--", linewidth=1)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlim(*xlim)
        ax.set_xticks(ticks)
        _style(ax)
    axes[0].set_yticks(range(len(rows)), rows, fontsize=8)
    axes[0].set_ylim(-0.6, len(rows) - 0.4)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def endorsement_profiles(table, conditional, path):
    # A: share of respondents endorsing each item (answer > 0), one line per dataset.
    # B: item-9 endorsement relative to the other items within rest-score strata.
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDTH, 3.4), constrained_layout=True,
                                 gridspec_kw={"width_ratios": [1.3, 1]})
    x = np.arange(1, 10)
    for name in table.columns:
        color, marker = STYLE[name]
        ls = "--" if "2021" in name else "-"
        a1.plot(x, table[name].to_numpy(), color=color, marker=marker, linestyle=ls,
                linewidth=2, markersize=5, label=name)
        c = conditional.loc[name].dropna()
        a2.plot(range(len(c)), c.to_numpy(), color=color, marker=marker, linestyle=ls,
                linewidth=2, markersize=5)
    a1.set_xticks(x, [f"Q{i}" for i in x])
    a1.set_ylabel("Endorsed (answer > 0), %", fontsize=8, color=INK2)
    a1.set_ylim(0, 100)
    a1.set_title("a  Item endorsement", fontsize=9, loc="left", color=INK)
    fig.legend(*a1.get_legend_handles_labels(), fontsize=7.5, frameon=False, loc="outside lower center",
               ncol=2)
    strata = list(conditional.columns)
    a2.set_xticks(range(len(strata)), [s.replace("-99", "+") for s in strata])
    a2.axhline(1.0, color=MUTED, linewidth=0.8, linestyle=":")
    a2.axhline(0.8, color=MUTED, linewidth=1, linestyle="--")
    a2.set_xlabel("Rest score", fontsize=8, color=INK2)
    a2.set_ylabel("Q9 / mean of Q1–Q8 endorsement", fontsize=8, color=INK2)
    a2.set_ylim(0, 1.4)
    a2.set_title("b  Q9 at equal severity", fontsize=9, loc="left", color=INK)
    for ax in (a1, a2):
        _style(ax)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def correlation_heatmaps(mats, path):
    # 2 x 2 grid so each matrix is large enough to print the coefficients
    ncol = 2
    nrow = int(np.ceil(len(mats) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(WIDTH, 2.75 * nrow), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    labels = [f"Q{i}" for i in range(1, 10)]
    for ax, (title, r) in zip(axes, mats.items()):
        im = ax.imshow(np.where(np.eye(9, dtype=bool), np.nan, r), cmap="Blues", vmin=0, vmax=0.8)
        ax.set_xticks(range(9), labels, fontsize=7.5, color=INK2)
        ax.set_yticks(range(9), labels, fontsize=7.5, color=INK2)
        ax.tick_params(length=0)
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        for i in range(9):
            for j in range(9):
                if i != j:
                    ax.text(j, i, f"{r[i, j]:.2f}".replace("0.", ".", 1), ha="center", va="center",
                            fontsize=6.5, color="white" if r[i, j] > 0.45 else INK)
        for s in ax.spines.values():
            s.set_visible(False)
    for ax in axes[len(mats):]:
        ax.set_visible(False)
    cb = fig.colorbar(im, ax=axes.tolist(), shrink=0.6, label="Pearson r")
    cb.ax.tick_params(labelsize=7.5)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def leakage_dotplot(table, path):
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0), constrained_layout=True)
    feature_sets = table["features"].unique()[::-1]
    datasets = table["dataset"].unique()
    offsets = np.linspace(0.18, -0.18, len(datasets))
    for ds, dy in zip(datasets, offsets):
        sub = table[table["dataset"] == ds].set_index("features").loc[feature_sets]
        color, marker = STYLE[ds]
        ax.errorbar(sub["macro_f1"], np.arange(len(feature_sets)) + dy, xerr=1.96 * sub["macro_f1_sd"],
                    fmt=marker, color=color, markersize=6, elinewidth=1.2, capsize=0, label=ds)
    ax.axvline(1.0, color=MUTED, linestyle="--", linewidth=1)
    ax.text(0.99, len(feature_sets) - 0.45, "PHQ-9 scoring rule = 1.00", ha="right",
            va="bottom", fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(feature_sets)), feature_sets, fontsize=8)
    ax.set_xlabel("Macro-F1, five severity classes (5-fold CV × 10)", fontsize=8, color=INK2)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(-0.6, len(feature_sets) - 0.1)
    _style(ax)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def transfer_figure(y, curves, path):
    # curves: label -> (prob, colour, linestyle, marker or None).
    # one legend below both panels keeps the lettering legible at text width
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDTH, 3.6), constrained_layout=True)
    handles = []
    for label, (prob, color, ls, marker) in curves.items():
        fpr, tpr, _ = roc_curve(y, prob)
        a1.plot(fpr, tpr, color=color, linestyle=ls, linewidth=1.5)
        handles.append(Line2D([], [], color=color, linestyle=ls, linewidth=1.5, marker=marker,
                              markersize=4.5, label=f"{label} (AUC {roc_auc_score(y, prob):.2f})"))
    a1.plot([0, 1], [0, 1], color=MUTED, linewidth=0.8, linestyle=":")
    a1.set_xlabel("1 – specificity", fontsize=8, color=INK2)
    a1.set_ylabel("Sensitivity", fontsize=8, color=INK2)
    a1.set_title("a  Discrimination (PHQ-9 ≥ 10)", fontsize=9, loc="left", color=INK)
    _style(a1)
    for label, (prob, color, ls, marker) in curves.items():
        if marker is None:
            continue
        g = pd.DataFrame({"p": prob, "y": y}).groupby(
            pd.qcut(prob, 10, duplicates="drop"), observed=True).mean()
        a2.plot(g["p"], g["y"], marker=marker, color=color, linestyle=ls, linewidth=1.5, markersize=4.5)
    a2.plot([0, 1], [0, 1], color=MUTED, linewidth=0.8, linestyle=":")
    a2.set_xlabel("Predicted risk (decile mean)", fontsize=8, color=INK2)
    a2.set_ylabel("Observed proportion", fontsize=8, color=INK2)
    a2.set_title("b  Calibration", fontsize=9, loc="left", color=INK)
    _style(a2)
    fig.legend(handles=handles, fontsize=7.5, frameon=False,
               loc="outside lower center", ncol=2)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
