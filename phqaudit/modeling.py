import numpy as np
import pandas as pd
from scipy import optimize, special
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, cohen_kappa_score,
                             f1_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_predict)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from .data import ITEMS, phq_binary, phq_total
from .leakage import scoring_rule

SEED = 42
SCREEN_FEATURES = ["q1", "q2", "age", "female"]  # PHQ-2 + demographics

MODELS = {
    "Logistic regression": (LogisticRegression(class_weight="balanced", max_iter=5000),
                            {"clf__C": [0.01, 0.1, 1, 10]}),
    "SVM (RBF)": (SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=SEED),
                  {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.1]}),
    "Random forest": (RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                             random_state=SEED, n_jobs=-1),
                      {"clf__max_depth": [3, 5, None], "clf__min_samples_leaf": [1, 10]}),
    "Gradient boosting": (HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
                          {"clf__max_depth": [2, 3], "clf__learning_rate": [0.05, 0.1]}),
}


# ---------------------------------------------------------------- leakage replication
def replicate_multiclass(df, features, n_rep=10):
    # Thesis protocol: standardise + linear SVC, 5-fold CV, five severity classes.
    y = scoring_rule(phq_total(df))
    rows = []
    for rep in range(n_rep):
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED + rep)
        pred = cross_val_predict(make_pipeline(StandardScaler(), SVC(kernel="linear")),
                                 df[features], y, cv=cv)
        rows.append([accuracy_score(y, pred), f1_score(y, pred, average="macro"),
                     cohen_kappa_score(y, pred, weights="quadratic")])
    rows = np.array(rows)
    names = ["accuracy", "macro_f1", "qwk"]
    return {**dict(zip(names, rows.mean(axis=0))),
            **{f"{n}_sd": s for n, s in zip(names, rows.std(axis=0, ddof=1))}}


def linear_item_weights(df, cutoff=10):
    # Relative linear-SVM weights of raw items; all ~1 means the model learned the sum.
    w = LinearSVC(C=10, max_iter=50000).fit(df[ITEMS], phq_binary(df, cutoff)).coef_.ravel()
    return w / w.mean()


# ---------------------------------------------------------------- screening task
def _tuned(model, grid):
    pipe = Pipeline([("sc", StandardScaler()), ("clf", clone(model))])
    return GridSearchCV(pipe, grid, scoring="roc_auc", n_jobs=-1,
                        cv=StratifiedKFold(3, shuffle=True, random_state=SEED))


def binary_metrics(y, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    return {"auc": roc_auc_score(y, prob),
            "sensitivity": ((pred == 1) & (y == 1)).sum() / (y == 1).sum(),
            "specificity": ((pred == 0) & (y == 0)).sum() / (y == 0).sum(),
            "brier": brier_score_loss(y, prob)}


def nested_cv(df, features=SCREEN_FEATURES, n_repeats=5, target=phq_binary):
    # Outer repeated 5-fold, inner 3-fold grid search on AUC. Returns mean/sd per model.
    # target: function mapping a frame to the binary outcome (default PHQ-9 >= 10).
    y, X = target(df), df[features]
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=SEED)
    rows = []
    for name, (model, grid) in MODELS.items():
        folds = pd.DataFrame([binary_metrics(y[te], _tuned(model, grid).fit(X.iloc[tr], y[tr])
                                             .predict_proba(X.iloc[te])[:, 1])
                              for tr, te in outer.split(X, y)])
        rows.append({"model": name, **folds.mean().to_dict(),
                     **{f"{k}_sd": v for k, v in folds.std(ddof=1).to_dict().items()}})
    return pd.DataFrame(rows)


def bootstrap_auc_ci(y, prob, n_boot=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            vals.append(roc_auc_score(y[i], prob[i]))
    return tuple(np.percentile(vals, [2.5, 97.5]))


def transfer(train_df, test_df, features=SCREEN_FEATURES, target=phq_binary):
    # Tune and fit on train_df, evaluate once on test_df (all models).
    y_tr, y_te = target(train_df), target(test_df)
    rows, probs = [], {}
    for name, (model, grid) in MODELS.items():
        prob = _tuned(model, grid).fit(train_df[features], y_tr).predict_proba(test_df[features])[:, 1]
        lo, hi = bootstrap_auc_ci(y_te, prob)
        rows.append({"model": name, **binary_metrics(y_te, prob), "auc_lo": lo, "auc_hi": hi})
        probs[name] = prob
    return pd.DataFrame(rows), probs


def training_bootstrap_auc(train_df, test_df, model, features=SCREEN_FEATURES, target=phq_binary,
                           n_boot=100, seed=SEED):
    # Transfer AUC when the training set is resampled. The test-set bootstrap
    # in `transfer` holds the fitted model fixed; this shows how much the AUC
    # depends on which training sample the model happened to see.
    rng = np.random.default_rng(seed)
    est, grid = MODELS[model]
    y_te, aucs = target(test_df), []
    for _ in range(n_boot):
        s = train_df.iloc[rng.integers(0, len(train_df), len(train_df))]
        prob = _tuned(est, grid).fit(s[features], target(s)).predict_proba(test_df[features])[:, 1]
        aucs.append(roc_auc_score(y_te, prob))
    aucs = np.array(aucs)
    return {"auc_median": np.median(aucs), "auc_p2.5": np.percentile(aucs, 2.5),
            "auc_p97.5": np.percentile(aucs, 97.5), "share_below_0.5": (aucs < 0.5).mean()}


def phq2_rule(df, cutoff=3, target=phq_binary):
    # Standard PHQ-2 screen (sum >= 3) against the target (default PHQ-9 >= 10).
    s, y = (df["q1"] + df["q2"]).to_numpy(), target(df)
    pred = (s >= cutoff).astype(int)
    return {"auc_phq2_sum": roc_auc_score(y, s),
            "sensitivity_phq2_ge3": ((pred == 1) & (y == 1)).sum() / y.sum(),
            "specificity_phq2_ge3": ((pred == 0) & (y == 0)).sum() / (1 - y).sum()}


# ---------------------------------------------------------------- calibration
def calibration_stats(y, prob):
    # Calibration-in-the-large (intercept with slope fixed at 1) and calibration slope.
    #
    # A shift in outcome prevalence between training and test data moves only
    # the intercept. After re-estimating the intercept on the test data
    # ("recalibrated"), the remaining error reflects the risk gradient: a slope
    # above 1 means predictions are too compressed, below 1 too extreme.
    p = np.clip(prob, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p))
    slope = LogisticRegression(C=1e6).fit(logit.reshape(-1, 1), y).coef_[0, 0]
    # intercept a solving mean(sigmoid(a + logit)) = mean(y); bracketed, so extreme
    # miscalibration cannot make it diverge (the mean is monotone in a)
    gap = lambda a: special.expit(a + logit).mean() - y.mean()
    a = optimize.brentq(gap, -60, 60) if gap(-60) < 0 < gap(60) else np.nan
    recal = special.expit(a + logit)
    return {"auc": roc_auc_score(y, prob), "brier": brier_score_loss(y, prob),
            "cal_intercept": a, "cal_slope": slope,
            "mean_predicted": prob.mean(), "observed": y.mean(),
            "expected_observed_ratio": prob.mean() / y.mean(),
            "brier_recalibrated": brier_score_loss(y, recal)}


def unweighted_lr():
    # Plain logistic regression, so predicted probabilities estimate risk.
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))


def out_of_fold_risk(df, features=SCREEN_FEATURES, target=phq_binary):
    return cross_val_predict(unweighted_lr(), df[features], target(df), method="predict_proba",
                             cv=StratifiedKFold(5, shuffle=True, random_state=SEED))[:, 1]


def transferred_risk(train_df, test_df, features=SCREEN_FEATURES, target=phq_binary):
    return unweighted_lr().fit(train_df[features], target(train_df)).predict_proba(
        test_df[features])[:, 1]
