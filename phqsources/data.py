import io
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
ITEMS = [f"q{i}" for i in range(1, 10)]
TEXT_ITEMS = [f"t{i}" for i in range(1, 10)]
FREQ = {"not at all": 0, "several days": 1,
        "more than half the days": 2, "nearly every day": 3}

MENDELEY_FILES = {1: "mendeley_v1.xlsx", 2: "mendeley_v2.csv", 3: "mendeley_v3.csv",
                  4: "mendeley_v4.csv", 5: "mendeley_v5.csv"}  # v6 re-uses the v5 file
NHANES_CYCLES = {"2017-2018": "J", "2021-2023": "L"}
# earlier cycles, used only as real-data controls for the audit (no sleep file needed)
NHANES_EXTRA = {"2005-2006": "D", "2007-2008": "E", "2009-2010": "F",
                "2011-2012": "G", "2013-2014": "H", "2015-2016": "I"}
# alpha selection for arm A8: the KG is rebuilt from D-H and alpha is chosen on cycle I
NHANES_DEV = {k: v for k, v in NHANES_EXTRA.items() if v != "I"}
NHANES_VAL = {"2015-2016": "I"}
# openly licensed (CC BY 4.0) real student samples from other countries, used
# only as real-data controls for the audit
EXTERNAL_FILES = {"Mexico": "figshare_mexico.csv", "Bangladesh": "figshare_bangladesh_depression.csv"}
# further real samples, used only by the cross-national LLM study (not by the audit controls)
SAMPLE_FILES = {"Brazil": "ibge_pns2019.zip", "UK": "figshare_uk.xlsx",
                "Lithuania": "plos_lithuania.sav", "Bangladesh2": "plos_bangladesh2.dta",
                "Kenya": "dryad_kenya.csv"}
SAMPLES = ("NHANES", "Brazil", "Mexico", "UK", "Lithuania", "Bangladesh", "Bangladesh2")
EXTRA_SAMPLES = ("Kenya",)  # supplementary only: women 18-24 recruited in an HIV-prevention (PrEP) study
# PNS 2019 asks the PHQ-9 in another order: these are items 1..9 (checked against the IBGE dictionary)
PNS_ITEMS = ("N012", "N016", "N010", "N011", "N014", "N017", "N013", "N015", "N018")
# the Kenyan file follows the adolescent version, with items 1/2 and 4/5 swapped (see its README)
KENYA_ITEMS = ("phq_2", "phq_1", "phq_3", "phq_5", "phq_4", "phq_6", "phq_7", "phq_8", "phq_9")


def _read(path):
    if path.suffix == ".xlsx":
        return pd.read_excel(path)
    return pd.read_csv(path, encoding="utf-8-sig")


def _frequency_items(block):
    items = block.apply(lambda s: s.astype(str).str.strip().str.lower().map(FREQ))
    if items.isna().any().any():
        raise ValueError("unmapped PHQ-9 response option")
    items.columns = ITEMS
    return items.astype(int)


def load_mendeley(version, data_dir=DATA_DIR):
    raw = _read(Path(data_dir) / MENDELEY_FILES[version])
    raw = raw.drop(columns=[c for c in raw.columns if str(c).startswith("Unnamed")])
    if version in (1, 2):
        # ID, nine free-text answers, stored total score, stored severity label
        out = raw.iloc[:, 1:10].apply(lambda s: s.astype(str).str.strip())
        out.columns = TEXT_ITEMS
        out["stored_score"] = raw["PHQ-9 Score"].astype(int)
        out["label"] = raw["Severity Level"].astype(str).str.strip()
        return out

    out = _frequency_items(raw.iloc[:, 2:11])
    out["age"] = raw["Age"].astype(int)
    out["female"] = (raw["Gender"].str.strip().str.lower() == "female").astype(int)
    if version == 3:
        out["sleep_quality"] = raw["Sleep Quality"].map(
            {"Excellent": 1, "Good": 2, "Fair": 3, "Poor": 4})
        out["stress"] = raw["Stress Level"].map(
            {"Low": 1, "Moderate": 2, "High": 3, "Very High": 4})
    elif version == 4:
        out["stored_score"] = raw["PHQ-9 Total Score"].astype(int)
        out["label"] = raw["Depression Level"].astype(str).str.strip()
    else:
        rating = {"Good": 1, "Average": 2, "Bad": 3, "Worst": 4}
        out["stored_score"] = raw["PHQ_Total"].astype(int)
        out["label"] = raw["PHQ_Severity"].astype(str).str.strip()
        out["sleep_quality"] = raw["Sleep Quality"].map(rating)
        out["study_pressure"] = raw["Study Pressure"].map(rating)
        out["financial_pressure"] = raw["Financial Pressure"].map(rating)
    return out


def load_nhanes(data_dir=DATA_DIR, age_range=(18, 25), cycles=NHANES_CYCLES, with_sleep=True):
    frames = []
    for cycle, suffix in cycles.items():
        # read_sas returns 0 as 5.4e-79; rounding restores the integer codes
        dpq = pd.read_sas(Path(data_dir) / f"DPQ_{suffix}.xpt").round(6)
        demo = pd.read_sas(Path(data_dir) / f"DEMO_{suffix}.xpt").round(6)
        d = dpq.merge(demo[["SEQN", "RIDAGEYR", "RIAGENDR"]], on="SEQN")
        if with_sleep:
            slq = pd.read_sas(Path(data_dir) / f"SLQ_{suffix}.xpt").round(6)
            # weekday sleep hours: SLD012 from 2015, SLD010H before (77/99 = refused/don't know)
            if "SLD012" not in slq:
                slq["SLD012"] = slq["SLD010H"].where(slq["SLD010H"] < 77)
            d = d.merge(slq[["SEQN", "SLD012"]], on="SEQN", how="left")
        codes = [f"DPQ0{i}0" for i in range(1, 10)]
        d = d[d[codes].isin([0, 1, 2, 3]).all(axis=1)]  # drop refused / don't know / missing
        d = d[d["RIDAGEYR"].between(*age_range)]
        out = d[codes].astype(int).set_axis(ITEMS, axis=1)
        out["age"] = d["RIDAGEYR"].astype(int)
        out["female"] = (d["RIAGENDR"] == 2).astype(int)
        if with_sleep:
            out["sleep_hours"] = d["SLD012"].fillna(d["SLD012"].median())
        out["cycle"] = cycle
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def load_external(name, data_dir=DATA_DIR):
    # Mexico: medical students of a private university, 2014, standard PHQ-9
    # (Lopez Tavera & Garcia, doi:10.6084/m9.figshare.1305817).
    # Bangladesh: students of 15 universities, online survey with a "in a
    # semester" time frame (Syeed et al., doi:10.6084/m9.figshare.25771164).
    # Respondents with any missing item are dropped; age is not used.
    raw = _read(Path(data_dir) / EXTERNAL_FILES[name])
    if name == "Mexico":
        items = raw[[f"phq{i}" for i in range(1, 10)]]
        female = raw["gender"].astype(str).str.strip().str.lower() == "f"
    else:
        items = raw.iloc[:, 7:16]
        female = raw["2. Gender"].astype(str).str.strip().str.lower() == "female"
    keep = items.notna().all(axis=1)
    out = items[keep].astype(int).set_axis(ITEMS, axis=1).reset_index(drop=True)
    out["female"] = female[keep].astype(int).to_numpy()
    return out


@lru_cache(maxsize=None)
def _read_pns(path):
    # Fixed-width microdata; N010..N018 are adjacent columns 564-572, coded 1-4 (9 = ignored).
    cols = {"C006": (107, 108), "C008": (116, 119), **{f"N0{i}": (553 + i, 554 + i) for i in range(10, 19)}}
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".txt"))
        with z.open(name) as f:
            rows = [[line[a:b] for a, b in cols.values()] for line in io.TextIOWrapper(f, "latin-1")
                    if line[563:572].strip()]
    return pd.DataFrame(rows, columns=list(cols)).apply(pd.to_numeric, errors="coerce")


def load_sample(name, data_dir=DATA_DIR):
    # Any real sample as ITEMS + female (+ age). Brazil: adults 18-25; UK, Lithuania, Bangladesh2: students 18-30.
    if name == "NHANES":
        return load_nhanes(data_dir)
    if name in EXTERNAL_FILES:
        return load_external(name, data_dir)
    path = Path(data_dir) / SAMPLE_FILES[name]
    if name == "Kenya":  # all women; age is only known as under 21 or not
        raw = pd.read_csv(path)
        out = raw[list(KENYA_ITEMS)].astype(int).set_axis(ITEMS, axis=1)
        return out.assign(female=1, age_band=raw["under21"].map({True: "18-20", False: "21-24"}))
    if name == "Brazil":
        raw = _read_pns(path)
        items, female, age, hi = raw[list(PNS_ITEMS)] - 1, raw["C006"].map({1: 0, 2: 1}), raw["C008"], 25
    elif name == "UK":
        raw = pd.read_excel(path)  # sex at birth: 1 male, 2 female
        items, female, age, hi = raw[[f"PHQ_{i}" for i in range(1, 10)]], raw["Sex"].map({1: 0, 2: 1}), raw["Age"], 30
    elif name == "Lithuania":
        raw = pd.read_spss(path, convert_categoricals=False)
        items, age, hi = raw[[f"PHQ9_{i}" for i in range(1, 10)]], raw["age"], 30
        female = raw["qgender"].map({0: 0, 1: 1})
    else:
        raw = pd.read_stata(path, convert_categoricals=False)  # 0 female, 1 male
        items, female, age, hi = raw[[f"PHQ_{i}" for i in range(1, 10)]], raw["Gender"].map({0: 1, 1: 0}), raw["Age"], 30
    keep = items.isin(range(4)).all(axis=1) & female.notna() & age.between(18, hi)
    out = items[keep].astype(int).set_axis(ITEMS, axis=1)
    return out.assign(female=female[keep].astype(int), age=age[keep].astype(int)).reset_index(drop=True)


def phq_total(df):
    return df[ITEMS].sum(axis=1)


def phq_binary(df, cutoff=10):
    return (phq_total(df) >= cutoff).astype(int).to_numpy()


def rest_binary(df, cutoff, items=ITEMS[2:]):
    # Target built only from items that are not model inputs (items 3-9 when the
    # inputs are the PHQ-2 items), avoiding part-whole overlap with the inputs.
    return (df[list(items)].sum(axis=1) >= cutoff).astype(int).to_numpy()
