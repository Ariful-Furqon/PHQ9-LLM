# Checks for the confirmatory study code. Uses made-up data only, never the held-out samples.
import importlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phqaudit import heldout
from phqaudit.data import ITEMS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
confirm = importlib.import_module("22_confirmatory")


def test_peru_item_order():
    assert heldout.PERU_ITEMS[8] == "QS700H"  # suicidal ideation is item 9
    assert heldout.PERU_ITEMS[5] == "QS700I"  # feeling bad about oneself is item 6
    assert len(set(heldout.PERU_ITEMS)) == 9


def test_prepare_exclusions():
    items = pd.DataFrame(np.zeros((5, 9)))
    items.iloc[1, 3], items.iloc[2, 0] = np.nan, 11
    out, flow = heldout.prepare(items, pd.Series([1, 1, 1, 2, 9]), pd.Series([30, 30, 30, 17, 40]), {1: 0, 2: 1})
    assert len(out) == 1 and list(out.columns) == ITEMS + ["female", "age"]
    assert flow == {"records": 5, "incomplete_or_invalid_items": 2, "under_18_or_no_age": 1, "sex_not_usable": 1, "kept": 1}


def test_unknown_sex_is_left_out_of_the_persona():
    assert confirm.persona("Poland", {"age": 81, "female": pd.NA}) == "You are an 81-year-old living in Poland."
    assert confirm.persona("Peru", {"age": 34, "female": 1}) == "You are a 34-year-old woman living in Peru."


@pytest.mark.parametrize("wins,worse_mean,expected", [(6, 2, "supported"), (5, 2, "supported"), (4, 2, "mixed"), (4, -9, "not supported")])
def test_verdict(wins, worse_mean, expected):
    w = pd.Series([2.0] * wins + [0.5] * (6 - wins))
    if worse_mean < 0:
        w.iloc[-1] = -20
    assert confirm.verdict(pd.Series([1.0] * 6), w, 6)["verdict"] == expected


def test_verdict_needs_every_sample():
    assert confirm.verdict(pd.Series([1.0] * 5 + [np.nan]), pd.Series([2.0] * 6), 6)["verdict"] == "not evaluable"


def test_heldout_is_locked_without_registration():
    for extra in ([], ["--registered", "https://example.com/abcde"]):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "22_confirmatory.py"), "analyse", *extra], capture_output=True, text=True)
        assert r.returncode == 1 and "locked" in r.stderr


def test_requests_for_made_up_targets():
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.integers(0, 4, (300, 9)), columns=ITEMS)
    data = {"Peru": x.assign(female=pd.array([0, 1] * 150, dtype="Int64"), age=rng.integers(18, 98, 300)),
            "Germany": x.assign(female=pd.array([pd.NA] * 300, dtype="Int64"), age=25)}
    build = lambda test: confirm.requests("m", test, data, 4, 5, 20)
    alone, sheets, ask = build("simulate"), build("sheets"), build("ask")
    assert (len(alone), len(sheets), len(ask)) == (8, 80, 40)
    assert len({r["key"] for r in alone + sheets + ask}) == 128
    german = [r for r in sheets if r["meta"]["cell"] == "Germany"]
    assert all(r["prompt"].startswith("You are a 25-year-old, a university student in Germany.") for r in german)
    r = next(r for r in sheets if r["meta"]["cell"] == "Peru" and r["meta"]["n_local"] == 10 and r["meta"]["draw"] == 2)
    shown = sorted(tuple(map(int, l.split())) for l in r["prompt"].splitlines() if len(l.split()) == 9 and l.replace(" ", "").isdigit())
    cal = x.to_numpy()[confirm.permutation(300, 2)[:10]]
    assert shown == sorted(map(tuple, cal.tolist()))  # the LLM sees exactly the respondents the copula gets
    assert "university students aged 18 or older in Germany" in ask[-1]["prompt"]
    assert "adults aged 18 or older living in Peru" in ask[0]["prompt"]
