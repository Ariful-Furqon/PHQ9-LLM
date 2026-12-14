import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from phqaudit.fidelity import (bartlett_sphericity, cronbach_alpha, fidelity_report, kmo,
                               parallel_analysis)
from phqaudit.leakage import (encode_labels, response_score_consistency, rule_agreement,
                              scoring_rule, sum_threshold_accuracy)


def one_factor_likert(n=600, k=9, loading=1.0, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 1))
    return np.clip(np.round(1 + loading * z + rng.normal(size=(n, k))), 0, 3)


def independent_likert(n=600, k=9, seed=0):
    return np.random.default_rng(seed).integers(0, 4, size=(n, k)).astype(float)


def test_alpha_identical_items_is_one():
    col = np.random.default_rng(1).integers(0, 4, size=(200, 1)).astype(float)
    assert cronbach_alpha(np.repeat(col, 5, axis=1)) == pytest.approx(1.0)


def test_fidelity_separates_factor_from_independent_data():
    real, fake = fidelity_report(one_factor_likert(), n_boot=100), fidelity_report(independent_likert(), n_boot=100)
    assert real["alpha"] > 0.7 and real["kmo"] > 0.8 and real["pa_factors"] == 1
    assert abs(fake["alpha"]) < 0.2 and fake["pa_factors"] == 0
    # simulated factor data share identical item marginals, so only the endorsement flag fires
    assert real["flags"] == "endorsement_cv < 0.1" and "alpha" in fake["flags"]


def test_kmo_and_bartlett_ranges():
    assert 0 < kmo(independent_likert()) < 1
    assert bartlett_sphericity(one_factor_likert())[2] < 1e-10
    assert bartlett_sphericity(independent_likert())[2] > 1e-3


def test_parallel_analysis_counts_factors():
    assert parallel_analysis(one_factor_likert(), n_iter=100) == 1
    assert parallel_analysis(independent_likert(), n_iter=100) == 0


def test_phq9_scoring_rule_cutpoints():
    totals = [0, 4, 5, 9, 10, 14, 15, 19, 20, 27]
    assert scoring_rule(totals).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_label_aliases_and_agreement():
    labels = ["None-minimal", "Mild", "Moderately severe", "Severe"]
    assert encode_labels(labels).tolist() == [0, 1, 3, 4]
    assert rule_agreement(labels, [2, 7, 17, 25]) == 1.0
    with pytest.raises(ValueError):
        encode_labels(["unknown"])


def test_sum_threshold_detects_rule_labels_only():
    items = independent_likert(n=1000)
    rule_labels = scoring_rule(items.sum(axis=1))
    random_labels = np.random.default_rng(2).integers(0, 5, size=len(items))
    assert sum_threshold_accuracy(items, rule_labels) > 0.99
    assert sum_threshold_accuracy(items, random_labels) < 0.4


def test_response_score_consistency():
    rng = np.random.default_rng(3)
    scores = rng.integers(0, 4, size=(500, 9))
    responses = pd.DataFrame(scores).apply(lambda s: s.map({0: "a", 1: "b", 2: "c", 3: "d"}))
    assert response_score_consistency(responses, scores.sum(axis=1))["r2_cv"] > 0.99
    assert response_score_consistency(responses, rng.integers(0, 28, 500))["r2_cv"] < 0.1


def test_endorsement_profile_flags_uniform_items():
    from phqaudit.fidelity import endorsement_profile
    uniform = endorsement_profile(independent_likert(), sensitive_item=8)
    assert uniform["endorsement_cv"] < 0.05 and 0.8 < uniform["sensitive_relative"] < 1.2
    rng = np.random.default_rng(4)
    rates = np.linspace(0.6, 0.05, 9)  # last item rarely endorsed
    x = (rng.random((2000, 9)) < rates).astype(float)
    graded = endorsement_profile(x, sensitive_item=8)
    assert graded["endorsement_cv"] > 0.3 and graded["sensitive_rank"] == 1
    assert graded["endorsement_equal_p"] < 1e-10 and uniform["endorsement_equal_p"] > 1e-3


def test_cochran_q_hand_computed():
    from phqaudit.fidelity import cochran_q
    # column totals 3, 2, 1; row totals 2, 1, 3, 0 -> Q = 2 * (3 * 14 - 36) / (18 - 14) = 3
    q, df, _ = cochran_q(np.array([[1, 1, 0], [1, 0, 0], [1, 1, 1], [0, 0, 0]]))
    assert q == pytest.approx(3.0) and df == 2


def test_label_determinism_detects_weighted_rules():
    from phqaudit.leakage import label_determinism
    items = independent_likert(n=1000)
    weighted = np.digitize(items @ np.array([2, 2, 1, 1, 1, 1, 1, 1, 3]), [6, 12, 18, 24])
    random_labels = np.random.default_rng(5).integers(0, 5, size=len(items))
    assert label_determinism(items, weighted)["linear_rule_accuracy"] > 0.95
    assert label_determinism(items, random_labels)["linear_rule_accuracy"] < 0.4


def test_conditional_ratio_separates_graded_from_flat_items():
    from phqaudit.fidelity import conditional_endorsement
    rng = np.random.default_rng(6)
    z = rng.normal(size=(3000, 1)) + rng.normal(size=(3000, 9))
    graded = np.digitize(z, [0.0, 1.0, 2.0]).astype(float)
    graded[:, 8] = np.digitize(z[:, 8], [1.8, 2.5, 3.0])  # item 9 much harder to endorse
    flat = np.digitize(z, [0.0, 1.0, 2.0]).astype(float)
    assert conditional_endorsement(graded, 8)["conditional_sensitive_ratio"] < 0.5
    assert 0.85 < conditional_endorsement(flat, 8)["conditional_sensitive_ratio"] < 1.15


def test_polychoric_recovers_latent_correlation():
    from phqaudit.fidelity import polychoric
    rng = np.random.default_rng(7)
    z = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], 5000)
    a, b = np.digitize(z[:, 0], [-0.3, 0.5, 1.2]), np.digitize(z[:, 1], [0.0, 0.8, 1.5])
    assert abs(polychoric(a, b) - 0.5) < 0.05
