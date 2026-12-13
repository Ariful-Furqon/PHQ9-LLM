# Loaders for the six held-out samples of the confirmatory study (docs/analysis_plan.md).
# Do not summarise PHQ-9 answers from these files before docs/analysis_plan.md is committed.
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

from .data import DATA_DIR, ITEMS

HELDOUT = ("Peru", "Germany", "Poland", "China", "SriLanka", "Indonesia")
COUNTRY = {"Peru": "Peru", "Germany": "Germany", "Poland": "Poland", "China": "China",
           "SriLanka": "Sri Lanka", "Indonesia": "Indonesia"}
STUDENTS = ("Germany",)
# ENDES asks the items in another order: H is suicidal ideation (item 9), I is feeling bad about oneself (item 6)
PERU_ITEMS = tuple(f"QS700{c}" for c in "ABCDEIFGH")
# female = 1; None = code not documented, so the persona omits sex and nobody is excluded on sex
SEX = {"Peru": {1: 0, 2: 1}, "Indonesia": {1: 0, 2: 1}, "China": {1: 0, 2: 1}, "SriLanka": {"M": 0, "F": 1},
       "Germany": None, "Poland": None}


def _raw(name, d):
    # Items in PHQ-9 order on a 0-3 scale (anything else is invalid), sex code, age.
    if name == "Peru":
        import pyreadstat
        with zipfile.ZipFile(d / "peru" / "968-1640.zip") as z, tempfile.TemporaryDirectory() as tmp:
            member = next(m for m in z.namelist() if m.endswith("CSALUD01_2024.sav"))
            path = Path(tmp) / "endes.sav"
            path.write_bytes(z.read(member))
            x = pyreadstat.read_sav(str(path), encoding="latin1", usecols=[*PERU_ITEMS, "QSSEXO", "QS23"])[0]
        return x[list(PERU_ITEMS)], x["QSSEXO"], x["QS23"]
    if name == "Indonesia":
        import pyreadstat
        x = pyreadstat.read_sav(str(next((d / "indonesia").glob("*.sav"))), encoding="latin1")[0]
        return x[[f"PHQ_{i}" for i in range(1, 10)]], x["Gender"], x["Age"]
    if name == "Germany":  # coded 1-4, 0 = missing
        x = pd.read_csv(next((d / "germany").glob("*.csv")), sep=None, engine="python", encoding="utf-8-sig")
        return x[[f"PHQ_{i}" for i in range(1, 10)]] - 1, x["Gender"], x["Age"]
    if name == "Poland":
        x = pd.read_csv(d / "poland" / "p", sep="\t", encoding="latin1")
        return x[[f"Phq9_{i}" for i in range(1, 10)]], x["Sex"], x["Age"]
    if name == "China":
        x = pd.read_excel(d / "china" / "raw_data.xlsx", sheet_name="Raw data")
        x = x[x["include"] == 1]  # the data authors' own quality flag
        return x[[f"phq{i}" for i in range(1, 10)]], x["gender"], x["age"]
    if name == "SriLanka":
        x = pd.read_csv(next((d / "srilanka").glob("*.csv")), encoding="utf-8-sig")
        return x[[f"PHQ{i}" for i in range(1, 10)]], x["Sex"], x["Age"]
    raise ValueError(f"unknown held-out sample {name!r}")


def prepare(items, sex, age, codes):
    # Nine valid answers, age 18 or over, and a known sex where the codes are documented.
    items = items.apply(pd.to_numeric, errors="coerce").set_axis(ITEMS, axis=1)
    age = pd.to_numeric(age, errors="coerce")
    valid, adult = items.isin(range(4)).all(axis=1), age >= 18
    female = sex.map(codes) if codes else pd.Series(pd.NA, index=sex.index)
    known = female.notna() if codes else pd.Series(True, index=sex.index)
    keep = valid & adult & known
    out = items[keep].astype(int).assign(female=female[keep].astype("Int64"), age=age[keep].astype(int))
    flow = {"records": len(items), "incomplete_or_invalid_items": int((~valid).sum()),
            "under_18_or_no_age": int((valid & ~adult).sum()), "sex_not_usable": int((valid & adult & ~known).sum()),
            "kept": int(keep.sum())}
    return out.reset_index(drop=True), flow


def load_heldout(name, data_dir=None):
    d = Path(data_dir or Path(DATA_DIR) / "heldout")
    return prepare(*_raw(name, d), SEX[name])
