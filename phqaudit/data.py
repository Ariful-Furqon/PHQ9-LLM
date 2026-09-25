# Loaders for the audited datasets.
#
# * Mendeley "PHQ-9 Student Depression Dataset" (Miraz, doi:10.17632/kkzjk253cy),
#   versions 1-4. Versions 1-2 hold free-text answers; versions 3-4 hold the
#   standard PHQ-9 frequency options.
# * NHANES Depression Screener (DPQ) with demographics and sleep, ages 18-25.
# * Two CC BY 4.0 student samples from Figshare (Mexico, Bangladesh), controls only.
#
# Every loader returns a frame with standard column names:
# q1..q9 (0-3 item scores), age, female, plus dataset-specific extras.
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
# openly licensed (CC BY 4.0) real student samples from other countries, used
# only as real-data controls for the audit
EXTERNAL_FILES = {"Mexico": "figshare_mexico.csv", "Bangladesh": "figshare_bangladesh_depression.csv"}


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


def phq_total(df):
    return df[ITEMS].sum(axis=1)


def phq_binary(df, cutoff=10):
    return (phq_total(df) >= cutoff).astype(int).to_numpy()


def rest_binary(df, cutoff, items=ITEMS[2:]):
    # Target built only from items that are not model inputs (items 3-9 when the
    # inputs are the PHQ-2 items), avoiding part-whole overlap with the inputs.
    return (df[list(items)].sum(axis=1) >= cutoff).astype(int).to_numpy()
