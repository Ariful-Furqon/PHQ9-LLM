# Psychometric fidelity checks for Likert questionnaire data.
#
# Real responses to a unidimensional depression scale share a common factor, so
# items correlate moderately and the scale is internally consistent. Data
# generated item-by-item (e.g. independent random draws) lack that covariance.
# Real items also differ in how easily they are endorsed: at the same overall
# severity, some symptoms (PHQ-9 item 9, thoughts of death or self-harm) are
# much rarer than others. The checks below quantify both properties.
import numpy as np
from scipy import optimize, stats

# Flag thresholds. alpha, mean inter-item r and KMO follow conventional lower
# bounds for a scale measuring one construct. endorsement_cv and
# conditional_sensitive_ratio are heuristics calibrated against real and
# simulated data (see scripts/05_controls.py).
THRESHOLDS = {"alpha": 0.70, "mean_interitem_r": 0.15, "kmo": 0.60, "endorsement_cv": 0.10}
CONDITIONAL_RATIO_MAX = 0.80
REST_BANDS = (0, 5, 10, 15, 100)  # strata of the rest score (total minus the item)


def _as_array(x):
    return np.asarray(x, dtype=float)


def _ci(values, estimate=None, level=0.95):
    # Percentile bootstrap interval; with `estimate`, bias-corrected (BC), which
    # matters for statistics such as a coefficient of variation that resampling
    # pushes away from the point estimate.
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    tail = (1 - level) / 2
    q = np.array([tail, 1 - tail])
    if estimate is not None:
        z0 = stats.norm.ppf(np.clip((values < estimate).mean(), 1e-3, 1 - 1e-3))
        q = stats.norm.cdf(2 * z0 + stats.norm.ppf(q))
    return tuple(np.quantile(values, q))


# ---------------------------------------------------------------- reliability
def cronbach_alpha(x):
    x = _as_array(x)
    k = x.shape[1]
    return k / (k - 1) * (1 - x.var(axis=0, ddof=1).sum() / x.sum(axis=1).var(ddof=1))


def alpha_ci(x, n_boot=1000, seed=0):
    x = _as_array(x)
    rng = np.random.default_rng(seed)
    return _ci([cronbach_alpha(x[rng.integers(0, len(x), len(x))]) for _ in range(n_boot)],
               estimate=cronbach_alpha(x))


def standardized_alpha(r):
    # Alpha implied by a correlation matrix; with polychoric input this is
    # ordinal alpha.
    k = len(r)
    mean_r = r[np.triu_indices(k, 1)].mean()
    return k * mean_r / (1 + (k - 1) * mean_r)


# ---------------------------------------------------------------- correlations
def interitem_correlations(x):
    r = np.corrcoef(_as_array(x), rowvar=False)
    return r[np.triu_indices_from(r, 1)]


def corrected_item_total(x):
    x = _as_array(x)
    total = x.sum(axis=1)
    return np.array([np.corrcoef(x[:, j], total - x[:, j])[0, 1] for j in range(x.shape[1])])


def _thresholds(v, levels):
    cum = np.cumsum([(v == c).mean() for c in levels])[:-1]
    return np.concatenate([[-8.0], stats.norm.ppf(np.clip(cum, 1e-6, 1 - 1e-6)), [8.0]])


def polychoric(a, b):
    # Two-step maximum-likelihood polychoric correlation of two ordinal variables:
    # thresholds from the marginals, then rho maximising the likelihood of the
    # contingency table under a bivariate normal latent model.
    a, b = np.asarray(a), np.asarray(b)
    la, lb = np.unique(a), np.unique(b)
    if len(la) < 2 or len(lb) < 2:
        return np.nan
    ta, tb = _thresholds(a, la), _thresholds(b, lb)
    counts = np.array([[np.sum((a == i) & (b == j)) for j in lb] for i in la])
    grid = np.array([[x, y] for x in ta for y in tb])

    def negloglik(rho):
        cdf = stats.multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf(grid)
        cdf = cdf.reshape(len(ta), len(tb))
        p = cdf[1:, 1:] - cdf[:-1, 1:] - cdf[1:, :-1] + cdf[:-1, :-1]
        return -(counts * np.log(np.clip(p, 1e-12, None))).sum()

    return optimize.minimize_scalar(negloglik, bounds=(-0.995, 0.995), method="bounded",
                                    options={"xatol": 1e-4}).x


def polychoric_matrix(x):
    x = np.asarray(x)
    k = x.shape[1]
    r = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            r[i, j] = r[j, i] = polychoric(x[:, i], x[:, j])
    # pairwise estimates need not be jointly positive definite; repair if needed
    w, v = np.linalg.eigh(r)
    if w.min() < 1e-6:
        r = v @ np.diag(np.clip(w, 1e-6, None)) @ v.T
        d = np.sqrt(np.diag(r))
        r = r / np.outer(d, d)
    return r


# ---------------------------------------------------------------- factorability
def kmo(x=None, r=None):
    # Kaiser-Meyer-Olkin measure of sampling adequacy (overall), from data or a
    # correlation matrix.
    r = np.corrcoef(_as_array(x), rowvar=False) if r is None else r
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


# ---------------------------------------------------------------- item marginals
def cochran_q(endorsed):
    # Cochran's Q test that k related binary variables (items endorsed or not by
    # the same respondents) share one endorsement rate. Returns Q, df, p.
    b = np.asarray(endorsed, dtype=float)
    k = b.shape[1]
    col, row = b.sum(axis=0), b.sum(axis=1)
    denom = k * row.sum() - (row ** 2).sum()
    q = (k - 1) * (k * (col ** 2).sum() - row.sum() ** 2) / denom if denom > 0 else 0.0
    return q, k - 1, stats.chi2.sf(q, k - 1)


def _endorsement(x, sensitive_item):
    rates = (x > 0).mean(axis=0)
    out = {"endorsement_cv": rates.std(ddof=0) / rates.mean(),
           "endorsement_min": rates.min(), "endorsement_max": rates.max(),
           "endorsement_equal_p": cochran_q(x > 0)[2]}
    if sensitive_item is not None:
        out["sensitive_relative"] = rates[sensitive_item] / np.delete(rates, sensitive_item).mean()
        out["sensitive_rank"] = int((rates < rates[sensitive_item]).sum() + 1)
    return out


def endorsement_profile(x, sensitive_item=None, n_boot=0, seed=0):
    # Item endorsement rates (share of non-zero answers) and how much they vary.
    #
    # sensitive_item: column index of an item expected to be rarely endorsed
    # (PHQ-9 item 9); its rate is reported relative to the mean rate of the
    # other items, with its rank (1 = least endorsed). n_boot > 0 adds a
    # bootstrap interval for that relative rate. The CV gets no interval: it is
    # bounded at 0 and resampling inflates it when the rates are nearly equal,
    # so bootstrap intervals can exclude the estimate. Cochran's Q p-value
    # (endorsement_equal_p) tests equal rates instead.
    x = _as_array(x)
    out = _endorsement(x, sensitive_item)
    if n_boot and sensitive_item is not None:
        rng = np.random.default_rng(seed)
        boots = [_endorsement(x[rng.integers(0, len(x), len(x))], sensitive_item)["sensitive_relative"]
                 for _ in range(n_boot)]
        out["sensitive_relative_lo"], out["sensitive_relative_hi"] = _ci(boots, estimate=out["sensitive_relative"])
    return out


def _conditional_ratio(x, sensitive_item, bands, min_n):
    endorsed = x > 0
    rest = x.sum(axis=1, keepdims=True) - x  # rest score of each item
    strata = np.digitize(rest, bands[1:-1])
    ratios, weights, per_stratum = [], [], {}
    for s in range(len(bands) - 1):
        in_s = strata == s
        n_s = in_s[:, sensitive_item].sum()
        if n_s < min_n:
            continue
        rates = np.array([endorsed[in_s[:, j], j].mean() if in_s[:, j].any() else np.nan
                          for j in range(x.shape[1])])
        others = np.nanmean(np.delete(rates, sensitive_item))
        if not others > 0:
            continue
        ratio = rates[sensitive_item] / others
        ratios.append(ratio)
        weights.append(n_s)
        per_stratum[f"{bands[s]}-{bands[s + 1] - 1}"] = ratio
    overall = np.average(ratios, weights=weights) if ratios else np.nan
    return overall, per_stratum


def conditional_endorsement(x, sensitive_item, bands=REST_BANDS, min_n=20, n_boot=0, seed=0):
    # Endorsement of the sensitive item relative to the other items among
    # respondents with the same rest score (total minus the item itself).
    #
    # Marginal rates shrink towards 100% as overall severity rises, so a genuine
    # high-severity sample can show flat marginals. Within rest-score strata,
    # real PHQ-9 data still show item 9 endorsed far less than other items;
    # generators that treat items as exchangeable give a ratio near 1.
    # Returns the stratum-size-weighted mean ratio and the per-stratum ratios.
    x = _as_array(x)
    overall, per_stratum = _conditional_ratio(x, sensitive_item, bands, min_n)
    out = {"conditional_sensitive_ratio": overall, "conditional_by_stratum": per_stratum}
    if n_boot:
        rng = np.random.default_rng(seed)
        boots = [_conditional_ratio(x[rng.integers(0, len(x), len(x))], sensitive_item,
                                    bands, min_n)[0] for _ in range(n_boot)]
        out["conditional_sensitive_ratio_lo"], out["conditional_sensitive_ratio_hi"] = _ci(boots, estimate=overall)
    return out


# ---------------------------------------------------------------- report
def fidelity_report(x, n_boot=1000, seed=0, sensitive_item=None, ordinal=True):
    # All fidelity statistics for an items matrix (rows = respondents).
    # ordinal=True adds polychoric mean r, ordinal alpha and polychoric KMO.
    x = _as_array(x)
    r = interitem_correlations(x)
    eig = np.sort(np.linalg.eigvalsh(np.corrcoef(x, rowvar=False)))[::-1]
    citc = corrected_item_total(x)
    chi2, df, p = bartlett_sphericity(x)
    lo, hi = alpha_ci(x, n_boot=n_boot, seed=seed) if n_boot else (np.nan, np.nan)
    rep = {
        "n": len(x),
        "alpha": cronbach_alpha(x), "alpha_lo": lo, "alpha_hi": hi,
        "mean_interitem_r": r.mean(), "min_interitem_r": r.min(), "max_interitem_r": r.max(),
        "citc_min": citc.min(), "citc_max": citc.max(),
        "kmo": kmo(x),
        "bartlett_chi2": chi2, "bartlett_df": df, "bartlett_p": p,
        "eig1": eig[0], "eig1_pct_var": eig[0] / x.shape[1] * 100,
        "pa_factors": parallel_analysis(x, seed=seed),
        **endorsement_profile(x, sensitive_item, n_boot=n_boot, seed=seed),
    }
    if ordinal:
        rp = polychoric_matrix(x)
        off = rp[np.triu_indices_from(rp, 1)]
        rep.update({"poly_mean_r": off.mean(), "poly_min_r": off.min(), "poly_max_r": off.max(),
                    "ordinal_alpha": standardized_alpha(rp), "poly_kmo": kmo(r=rp)})
    if sensitive_item is not None:
        cond = conditional_endorsement(x, sensitive_item, n_boot=n_boot, seed=seed)
        rep.update({k: v for k, v in cond.items() if k != "conditional_by_stratum"})
        rep.update({f"conditional_ratio_rest_{k}": v for k, v in cond["conditional_by_stratum"].items()})
    rep["flags"] = flags(rep)
    return rep


def flags(rep):
    out = [f"{k} < {v}" for k, v in THRESHOLDS.items() if rep[k] < v]
    if rep["pa_factors"] == 0:
        out.append("no factor retained by parallel analysis")
    if rep.get("conditional_sensitive_ratio", 0) >= CONDITIONAL_RATIO_MAX:
        out.append(f"conditional_sensitive_ratio >= {CONDITIONAL_RATIO_MAX}")
    return "; ".join(out)
