# Scoring-rule leakage and internal-consistency checks.
#
# A questionnaire severity label is usually a fixed function of the item sum.
# Predicting it from the items is then tautological: the published scoring rule
# is already 100% accurate. These checks detect that situation, and also the
# opposite failure, where stored scores or labels do not follow from the answers.
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.tree import DecisionTreeClassifier

PHQ9_BINS = [-1, 4, 9, 14, 19, 27]  # Kroenke et al. (2001)
PHQ9_LEVELS = ["minimal", "mild", "moderate", "moderately severe", "severe"]
_ALIASES = {"none-minimal": "minimal", "none": "minimal", "moderately-severe": "moderately severe"}


def scoring_rule(total, bins=PHQ9_BINS):
    # Severity code (0..k-1) from total score.
    return pd.cut(pd.Series(total), bins, labels=False).astype(int).to_numpy()


def encode_labels(labels, levels=PHQ9_LEVELS):
    norm = pd.Series(labels).astype(str).str.strip().str.lower().replace(_ALIASES)
    codes = norm.map({lv: i for i, lv in enumerate(levels)})
    if codes.isna().any():
        raise ValueError(f"unknown labels: {sorted(norm[codes.isna()].unique())}")
    return codes.astype(int).to_numpy()


def rule_agreement(labels, total, bins=PHQ9_BINS, levels=PHQ9_LEVELS):
    # Share of stored labels equal to the published scoring rule.
    return float((encode_labels(labels, levels) == scoring_rule(total, bins)).mean())


def sum_threshold_accuracy(items, y, seed=0):
    # CV accuracy of the best thresholds on the item sum alone.
    #
    # Needs no knowledge of the official cut-points: a value near 1 means the
    # label is a monotone step function of the sum, so any model given the items
    # can recover it without learning anything else.
    total = np.asarray(items, dtype=float).sum(axis=1).reshape(-1, 1)
    y = np.asarray(y)
    tree = DecisionTreeClassifier(max_leaf_nodes=len(np.unique(y)), random_state=seed)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return float((cross_val_predict(tree, total, y, cv=cv) == y).mean())


def label_determinism(items, y, seed=0):
    # General check for labels produced by a deterministic rule of the items,
    # beyond step functions of the unweighted sum:
    # - duplicate_consistency: among respondents sharing an identical item
    #   vector, the share whose label equals the majority label of that vector
    #   (1 for any deterministic rule; needs duplicated vectors);
    # - linear_rule_accuracy: CV accuracy of a nearly unregularised multinomial
    #   logistic regression on the items. Any threshold rule on a weighted sum
    #   (including reverse-coded items and subscales) is recovered almost
    #   perfectly; labels carrying other information are not.
    x = np.asarray(items, dtype=float)
    y = np.asarray(y)
    keys = pd.Series([row.tobytes() for row in x])
    groups = pd.DataFrame({"key": keys, "y": y})
    dup = groups[groups.duplicated("key", keep=False)]
    if len(dup):
        majority = dup.groupby("key")["y"].agg(lambda s: s.value_counts().iloc[0])
        consistency = majority.sum() / len(dup)
    else:
        consistency = np.nan
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    model = LogisticRegression(C=1e4, max_iter=20000)
    return {"duplicate_rows": int(len(dup)), "duplicate_consistency": float(consistency),
            "linear_rule_accuracy": float((cross_val_predict(model, x, y, cv=cv) == y).mean())}


def response_score_consistency(responses, stored_score, seed=0):
    # Cross-validated R^2 of the stored total regressed on one-hot answers.
    #
    # For a genuine sum score this is ~1; values near 0 mean the stored score is
    # unrelated to the recorded answers.
    onehot = pd.get_dummies(pd.DataFrame(responses).astype(str)).astype(float)
    y = np.asarray(stored_score, dtype=float)
    return {
        "r2_in_sample": float(LinearRegression().fit(onehot, y).score(onehot, y)),
        "r2_cv": float(cross_val_score(LinearRegression(), onehot, y, scoring="r2",
                                       cv=5).mean()),
        "n_parameters": onehot.shape[1],
    }


def audit_labels(items=None, labels=None, stored_score=None, responses=None):
    # Run every applicable check and return a flat dict.
    out = {}
    if items is not None:
        total = np.asarray(items).sum(axis=1)
        out["sum_threshold_accuracy_rule_labels"] = sum_threshold_accuracy(items, scoring_rule(total))
        if stored_score is not None:
            out["stored_score_equals_item_sum"] = float((np.asarray(stored_score) == total).mean())
        if labels is not None:
            out["stored_label_equals_rule"] = rule_agreement(labels, total)
            out["sum_threshold_accuracy_stored_labels"] = sum_threshold_accuracy(
                items, encode_labels(labels))
        target = encode_labels(labels) if labels is not None else scoring_rule(total)
        out.update({f"determinism_{k}": v for k, v in label_determinism(items, target).items()})
    if responses is not None and stored_score is not None:
        out.update({f"response_score_{k}": v for k, v in
                    response_score_consistency(responses, stored_score).items()})
    if labels is not None and stored_score is not None:
        out["stored_label_equals_rule_of_stored_score"] = rule_agreement(labels, stored_score)
    return out
