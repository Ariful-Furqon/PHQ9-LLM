# Checks for the stand-alone copula function. Uses made-up data only.
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import borrow_copula as bc
from phqsources.baselines import _nearest_correlation

conf = importlib.import_module("22_confirmatory")
DONORS = bc.load_donors(Path(__file__).resolve().parents[1] / "examples/phq9_donors.json")


def made_up(n, seed, rho=.5):
    r = np.full((9, 9), rho) + (1 - rho) * np.eye(9)
    return bc._draw(r, np.tile([0., .8, 1.5], (9, 1)), n, np.random.default_rng(seed))


def test_same_result_as_study_code():
    a, b, cal = made_up(400, 1), made_up(300, 2, .3), made_up(25, 3)
    fits = [conf.describe(a), conf.describe(b)]
    r, p = (np.mean([f[k] for f in fits], axis=0) for k in ("r", "p"))
    study = conf.borrow.generate(_nearest_correlation(r), conf.borrow.margins(cal, p), 200, 5)
    assert (bc.simulate(cal, [bc.summarize(a), bc.summarize(b)], 200, seed=5).to_numpy() == study).all()


def test_margins_follow_local_sample():
    local = pd.DataFrame(made_up(60, 4), columns=[f"phq{i}" for i in range(1, 10)])
    sim = bc.simulate(local, DONORS, 20_000, donor_weight=0)
    assert list(sim.columns) == list(local.columns)
    assert np.abs(sim.mean() - local.mean()).max() < .05


def test_check_detects_wrong_correlations():
    donors = [bc.summarize(made_up(2000, 6, .5))]
    assert bc.check(made_up(100, 7, .5), donors, 200).p_value > .05
    assert bc.check(made_up(100, 8, .0), donors, 200).p_value < .05


def test_bad_input():
    x = made_up(20, 9)
    with pytest.raises(ValueError, match="from 0 to 3"):
        bc.simulate(x + 1, DONORS)
    with pytest.raises(ValueError, match="items"):
        bc.simulate(x[:, :8], DONORS)
    with pytest.raises(ValueError, match="no donor named"):
        bc.load_donors(Path(__file__).resolve().parents[1] / "examples/phq9_donors.json", ["Atlantis"])
    with pytest.warns(UserWarning, match="1 rows"):
        bc.simulate(pd.DataFrame(x).astype(float).mask(lambda d: (d.index == 0)[:, None] & (d.columns == 0)), DONORS)
