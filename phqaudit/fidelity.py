# Psychometric fidelity checks for Likert questionnaire data.
#
# Real responses to a unidimensional depression scale share a common factor, so
# items correlate moderately and the scale is internally consistent. Data
# generated item-by-item (e.g. independent random draws) lack that covariance.
# The checks below quantify it and flag values outside accepted ranges.
import numpy as np
from scipy import stats

# Conventional thresholds (Nunnally 1978; Clark & Watson 1995; Kaiser 1974).
# endorsement_cv is a heuristic floor: real PHQ-9 items differ widely in how
# often they are endorsed (fatigue common, self-harm rare), whereas item-wise
# generated data give near-identical rates.
THRESHOLDS = {"alpha": 0.70, "mean_interitem_r": 0.15, "kmo": 0.60, "endorsement_cv": 0.10}


def _as_array(x):
    return np.asarray(x, dtype=float)


def cronbach_alpha(x):
    x = _as_array(x)
    k = x.shape[1]
    return k / (k - 1) * (1 - x.var(axis=0, ddof=1).sum() / x.sum(axis=1).var(ddof=1))


def alpha_ci(x, n_boot=1000, seed=0, level=0.95):
    x = _as_array(x)
    rng = np.random.default_rng(seed)
    boots = [cronbach_alpha(x[rng.integers(0, len(x), len(x))]) for _ in range(n_boot)]
    tail = (1 - level) / 2 * 100
    return tuple(np.percentile(boots, [tail, 100 - tail]))


def interitem_correlations(x):
    r = np.corrcoef(_as_array(x), rowvar=False)
    return r[np.triu_indices_from(r, 1)]


def corrected_item_total(x):
    x = _as_array(x)
    total = x.sum(axis=1)
    return np.array([np.corrcoef(x[:, j], total - x[:, j])[0, 1] for j in range(x.shape[1])])


def kmo(x):
    # Kaiser-Meyer-Olkin measure of sampling adequacy (overall).
    r = np.corrcoef(_as_array(x), rowvar=False)
    inv = np.linalg.inv(r)
    partial = -inv / np.sqrt(np.outer(np.diag(inv), np.diag(inv)))
    off = ~np.eye(len(r), dtype=bool)
    r2, p2 = (r[off] ** 2).sum(), (partial[off] ** 2).sum()
    return r2 / (r2 + p2)


def bartlett_sphericity(x):
    # Test H0: the correlation matrix is an identity matrix.
    x = _as_array(x)
    n, p = x.shape
    r = np.corrcoef(x, rowvar=False)
    chi2 = -(n - 1 - (2 * p + 5) / 6) * np.log(np.linalg.det(r))
    df = p * (p - 1) / 2
    return chi2, df, stats.chi2.sf(chi2, df)


def parallel_analysis(x, n_iter=500, seed=0, quantile=95):
    # Horn's parallel analysis with a column-permutation null.
    #
    # Returns the number of leading eigenvalues that exceed the chosen quantile
    # of eigenvalues from data whose columns were shuffled independently.
    x = _as_array(x)
    rng = np.random.default_rng(seed)
    observed = np.sort(np.linalg.eigvalsh(np.corrcoef(x, rowvar=False)))[::-1]
    null = np.empty((n_iter, x.shape[1]))
    for i in range(n_iter):
        shuffled = np.column_stack([rng.permutation(col) for col in x.T])
        null[i] = np.sort(np.linalg.eigvalsh(np.corrcoef(shuffled, rowvar=False)))[::-1]
    threshold = np.percentile(null, quantile, axis=0)
    above = observed > threshold
    return int(np.argmin(above)) if not above.all() else len(above)


def endorsement_profile(x, sensitive_item=None):
    # Item endorsement rates (share of non-zero answers) and how much they vary.
    #
    # sensitive_item: column index of an item expected to be rarely endorsed
    # (PHQ-9 item 9, thoughts of death or self-harm); its rate is reported
    # relative to the mean rate of the other items, together with its rank
    # (1 = least endorsed).
    x = _as_array(x)
    rates = (x > 0).mean(axis=0)
    out = {"endorsement_cv": rates.std(ddof=0) / rates.mean(),
           "endorsement_min": rates.min(), "endorsement_max": rates.max()}
    if sensitive_item is not None:
        others = np.delete(rates, sensitive_item)
        out["sensitive_relative"] = rates[sensitive_item] / others.mean()
        out["sensitive_rank"] = int((rates < rates[sensitive_item]).sum() + 1)
    return out


def fidelity_report(x, n_boot=1000, seed=0, sensitive_item=None):
    # All fidelity statistics for an items matrix (rows = respondents).
    x = _as_array(x)
    r = interitem_correlations(x)
    eig = np.sort(np.linalg.eigvalsh(np.corrcoef(x, rowvar=False)))[::-1]
    citc = corrected_item_total(x)
    chi2, df, p = bartlett_sphericity(x)
    lo, hi = alpha_ci(x, n_boot=n_boot, seed=seed)
    rep = {
        "n": len(x),
        "alpha": cronbach_alpha(x), "alpha_lo": lo, "alpha_hi": hi,
        "mean_interitem_r": r.mean(), "min_interitem_r": r.min(), "max_interitem_r": r.max(),
        "citc_min": citc.min(), "citc_max": citc.max(),
        "kmo": kmo(x),
        "bartlett_chi2": chi2, "bartlett_df": df, "bartlett_p": p,
        "eig1": eig[0], "eig1_pct_var": eig[0] / x.shape[1] * 100,
        "pa_factors": parallel_analysis(x, seed=seed),
        **endorsement_profile(x, sensitive_item),
    }
    rep["flags"] = flags(rep)
    return rep


def flags(rep):
    out = [f"{k} < {v}" for k, v in THRESHOLDS.items() if rep[k] < v]
    if rep["pa_factors"] == 0:
        out.append("no factor retained by parallel analysis")
    return "; ".join(out)
