# Distances between a real and a synthetic item sample (scores 0-3).
import numpy as np
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

from .fidelity import polychoric_matrix

LEVELS = 4
SEVERITY_EDGES = (0, 5, 10, 15, 20, 28)


def _arr(x):
    return np.asarray(x, dtype=int)


def _onehot(x):
    return np.concatenate([(x == c).astype(float) for c in range(LEVELS)], axis=1)


def total_matched(real, syn, min_total=0, max_total=27, seed=0):
    # Subsample both sets so each total score has the same count in each.
    real, syn = _arr(real), _arr(syn)
    rng = np.random.default_rng(seed)
    tr, ts = real.sum(1), syn.sum(1)
    keep_r, keep_s = [], []
    for t in range(min_total, max_total + 1):
        ir, is_ = np.flatnonzero(tr == t), np.flatnonzero(ts == t)
        m = min(len(ir), len(is_))
        if m:
            keep_r += list(rng.choice(ir, m, replace=False))
            keep_s += list(rng.choice(is_, m, replace=False))
    return real[keep_r], syn[keep_s]


def _cv_auc(x0, x1, seed=0):
    if min(len(x0), len(x1)) < 10:
        return np.nan
    X = np.vstack([_onehot(x0), _onehot(x1)])
    y = np.r_[np.zeros(len(x0)), np.ones(len(x1))]
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed)
    p = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


def c2st_auc(real, syn, seed=0):
    # Classifier two-sample test: cross-validated AUC for real vs synthetic (0.5 = indistinguishable).
    return _cv_auc(_arr(real), _arr(syn), seed)


def matched_separability_auc(real, syn, min_total=1, seed=0):
    # C2ST restricted to total-matched respondents: can item patterns alone tell them apart?
    r, s = total_matched(real, syn, min_total=min_total, seed=seed)
    return _cv_auc(r, s, seed), len(r)


def matched_response_style(real, syn, min_total=10, seed=0):
    # Total-matched, total >= min_total: share of 'not at all' answers and of endorse-all on items 1-8.
    r, s = total_matched(real, syn, min_total=min_total, seed=seed)
    f = lambda x: ((x == 0).mean() if len(x) else np.nan,
                   (x[:, :8] > 0).all(1).mean() if len(x) else np.nan)
    (r0, rall), (s0, sall) = f(r), f(s)
    return {"n_matched": len(r), "real_not_at_all": r0, "syn_not_at_all": s0,
            "real_endorse_all_1_8": rall, "syn_endorse_all_1_8": sall}


def _mean_pairwise_l1(x, max_n=400, rng=None):
    if len(x) < 2:
        return np.nan
    if len(x) > max_n:
        x = x[rng.choice(len(x), max_n, replace=False)]
    d = np.abs(x[:, None, :] - x[None, :, :]).sum(2)
    return d[np.triu_indices(len(x), 1)].mean()


def variation_ratio(real, syn, seed=0):
    # Real / synthetic L1 distance within equal totals; > 1 = synthetic too uniform.
    r, s = total_matched(real, syn, min_total=1, seed=seed)
    rng = np.random.default_rng(seed)
    num, den, w = 0.0, 0.0, 0
    for t in np.unique(r.sum(1)):
        rt, st = r[r.sum(1) == t], s[s.sum(1) == t]
        if len(rt) >= 2:
            dr, ds = _mean_pairwise_l1(rt, rng=rng), _mean_pairwise_l1(st, rng=rng)
            num, den, w = num + dr * len(rt), den + ds * len(rt), w + len(rt)
    return num / den if den > 0 else np.inf if num > 0 else np.nan


def unique_pattern_share(x):
    x = _arr(x)
    return len({tuple(row) for row in x}) / len(x) if len(x) else np.nan


def _residual_corr(x):
    # Item scores minus their mean among respondents with the same total.
    x = _arr(x).astype(float)
    t = x.sum(1)
    res = x.copy()
    for v in np.unique(t):
        m = t == v
        res[m] -= x[m].mean(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.corrcoef(res, rowvar=False)
    return r[np.triu_indices(x.shape[1], 1)]


def residual_correlation_similarity(real, syn):
    # Agreement of total-adjusted residual correlations (1 = same).
    a, b = _residual_corr(real), _residual_corr(syn)
    ok = ~(np.isnan(a) | np.isnan(b))
    return stats.pearsonr(a[ok], b[ok])[0] if ok.sum() > 2 and np.std(b[ok]) > 0 else np.nan


def _loadings(x):
    r = polychoric_matrix(_arr(x))
    w, v = np.linalg.eigh(r)
    l = v[:, -1] * np.sqrt(w[-1])
    return l * np.sign(l.sum()), r


def tucker_phi(real, syn, n_perm=500, seed=0):
    # Tucker's phi of one-factor loadings, with item-permutation null (Lukauskas 2026).
    lr, _ = _loadings(real)
    ls, _ = _loadings(syn)
    phi = lambda a, b: (a @ b) / np.sqrt((a @ a) * (b @ b))
    obs = phi(lr, ls)
    rng = np.random.default_rng(seed)
    null = np.array([phi(lr, rng.permutation(ls)) for _ in range(n_perm)])
    return {"tucker_phi": obs, "tucker_null_mean": null.mean(), "tucker_p_perm": (null >= obs).mean()}


def polychoric_frobenius(real, syn):
    # Frobenius norm of the difference between polychoric matrices, off-diagonal only.
    a, b = polychoric_matrix(_arr(real)), polychoric_matrix(_arr(syn))
    d = a - b
    np.fill_diagonal(d, 0)
    return np.sqrt((d ** 2).sum() / 2)


def total_wasserstein(real, syn):
    return stats.wasserstein_distance(_arr(real).sum(1), _arr(syn).sum(1))


def _jsd(p, q):
    p, q = np.asarray(p, float) + 1e-12, np.asarray(q, float) + 1e-12
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2
    return 0.5 * (p * np.log2(p / m)).sum() + 0.5 * (q * np.log2(q / m)).sum()


def severity_jsd(real, syn):
    h = lambda x: np.histogram(_arr(x).sum(1), bins=SEVERITY_EDGES)[0]
    return _jsd(h(real), h(syn))


def item_tvd(real, syn):
    # Mean over items of the total variation distance between answer distributions.
    real, syn = _arr(real), _arr(syn)
    out = []
    for j in range(real.shape[1]):
        p = np.bincount(real[:, j], minlength=LEVELS) / len(real)
        q = np.bincount(syn[:, j], minlength=LEVELS) / len(syn)
        out.append(0.5 * np.abs(p - q).sum())
    return float(np.mean(out))


def compare(real, syn, seed=0):
    # All distance metrics between a real and a synthetic sample, as one flat dict.
    real, syn = _arr(real), _arr(syn)
    auc_m, n_m = matched_separability_auc(real, syn, seed=seed)
    out = {"n_syn": len(syn), "c2st_auc": c2st_auc(real, syn, seed),
           "matched_sep_auc": auc_m, "matched_sep_n": n_m,
           "variation_ratio": variation_ratio(real, syn, seed),
           "unique_pattern_share": unique_pattern_share(syn),
           "residual_corr_similarity": residual_correlation_similarity(real, syn),
           "total_wasserstein": total_wasserstein(real, syn),
           "severity_jsd": severity_jsd(real, syn), "item_tvd": item_tvd(real, syn),
           **matched_response_style(real, syn, seed=seed)}
    try:
        out["polychoric_frobenius"] = polychoric_frobenius(real, syn)
        out.update(tucker_phi(real, syn, seed=seed))
    except Exception:  # degenerate synthetic sample (e.g. a constant item)
        out.update({"polychoric_frobenius": np.nan, "tucker_phi": np.nan,
                    "tucker_null_mean": np.nan, "tucker_p_perm": np.nan})
    return out
