# Personas from real demographic rows (never item responses).
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import DATA_DIR, EXTERNAL_FILES, NHANES_VAL, load_nhanes

POPULATIONS = ("NHANES", "Mexico", "Bangladesh", "NHANES-val")
_PREFIX = {"NHANES-val": "NV"}  # keeps persona ids distinct from NHANES

_BD_YEAR = {"First Year or Equivalent": 1, "Second Year or Equivalent": 2,
            "Third Year or Equivalent": 3, "Fourth Year or Equivalent": 4}
_ORDINAL = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth"}


def demographics(population, data_dir=DATA_DIR):
    # One row per real respondent: age, age_band, female, sleep_hours, year_of_study.
    if population in ("NHANES", "NHANES-val"):
        d = load_nhanes(data_dir, cycles=NHANES_VAL) if population == "NHANES-val" else load_nhanes(data_dir)
        return pd.DataFrame({"age": d["age"], "age_band": None, "female": d["female"],
                             "sleep_hours": d["sleep_hours"].round(), "year_of_study": None})
    raw = pd.read_csv(Path(data_dir) / EXTERNAL_FILES[population], encoding="utf-8-sig")
    if population == "Mexico":
        raw = raw[raw["age"].between(17, 30)]  # drops implausible ages (e.g. 12)
        return pd.DataFrame({"age": raw["age"].astype(int), "age_band": None,
                             "female": (raw["gender"].astype(str).str.strip().str.lower() == "f").astype(int),
                             "sleep_hours": None, "year_of_study": raw["school_year"].astype(int)})
    if population == "Bangladesh":
        gender = raw["2. Gender"].astype(str).str.strip().str.lower()
        raw = raw[gender.isin(["male", "female"]) & raw["1. Age"].isin(["18-22", "23-26", "27-30"])]
        return pd.DataFrame({"age": None, "age_band": raw["1. Age"],
                             "female": (raw["2. Gender"].str.strip().str.lower() == "female").astype(int),
                             "sleep_hours": None,
                             "year_of_study": raw["5. Academic Year"].map(_BD_YEAR)})
    raise ValueError(f"unknown population {population!r}")


def sample_personas(population, n, seed=0, data_dir=DATA_DIR):
    # Same personas for a given (population, seed), so every arm sees them.
    d = demographics(population, data_dir)
    rng = np.random.default_rng(seed)
    out = d.iloc[rng.integers(0, len(d), n)].reset_index(drop=True)
    out.insert(0, "persona_id", [f"{_PREFIX.get(population, population[:2].upper())}{seed:02d}-{i:05d}" for i in range(n)])
    out.insert(1, "population", population)
    return out.astype(object).where(out.notna(), None)


def _article(age):
    return "an" if int(age) in (8, 11, 18) or 80 <= int(age) <= 89 else "a"


def persona_text(p):
    sex = "woman" if p["female"] else "man"
    if p["population"] == "NHANES":
        s = f"You are {_article(p['age'])} {int(p['age'])}-year-old {sex} living in the United States."
        if p.get("sleep_hours") is not None:
            s += f" You usually sleep about {int(p['sleep_hours'])} hours a night on weekdays."
        return s
    year = p.get("year_of_study")
    year_txt = f" in your {_ORDINAL[int(year)]} year" if year and int(year) in _ORDINAL else ""
    if p["population"] == "Mexico":
        return (f"You are {_article(p['age'])} {int(p['age'])}-year-old {sex}, a medical student{year_txt} "
                f"at a private university in Mexico.")
    return (f"You are a {sex} aged {p['age_band']}, a university student{year_txt} "
            f"in Bangladesh.")
