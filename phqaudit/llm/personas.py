# Personas from real demographic rows (never item responses).
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import DATA_DIR, EXTERNAL_FILES, NHANES_VAL, SAMPLE_FILES, load_nhanes, load_sample

POPULATIONS = ("NHANES", "Mexico", "Bangladesh", "NHANES-val") + tuple(SAMPLE_FILES)
_PREFIX = {"NHANES-val": "NV", "Bangladesh2": "B2"}  # keeps persona ids distinct from NHANES

_BD_YEAR = {"First Year or Equivalent": 1, "Second Year or Equivalent": 2,
            "Third Year or Equivalent": 3, "Fourth Year or Equivalent": 4}
_ORDINAL = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth"}


def demographics(population, data_dir=DATA_DIR):
    # One row per real respondent: age, age_band, female, sleep_hours, year_of_study.
    if population in ("NHANES", "NHANES-val"):
        d = load_nhanes(data_dir, cycles=NHANES_VAL) if population == "NHANES-val" else load_nhanes(data_dir)
        return pd.DataFrame({"age": d["age"], "age_band": None, "female": d["female"],
                             "sleep_hours": d["sleep_hours"].round(), "year_of_study": None})
    if population in SAMPLE_FILES:
        d = load_sample(population, data_dir)
        return pd.DataFrame({"age": d.get("age"), "age_band": d.get("age_band"), "female": d["female"],
                             "sleep_hours": None, "year_of_study": None})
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


_COUNTRY = {"NHANES": "the United States", "NHANES-val": "the United States", "Brazil": "Brazil", "Mexico": "Mexico",
            "UK": "the United Kingdom", "Lithuania": "Lithuania", "Bangladesh": "Bangladesh",
            "Bangladesh2": "Bangladesh", "Kenya": "Kenya"}
_GENERAL = ("NHANES", "NHANES-val", "Brazil", "Kenya")  # general-population samples; the others are students


def core_text(p):
    # Same wording for every sample: age, sex, student or not, country.
    sex, country = "woman" if p["female"] else "man", _COUNTRY[p["population"]]
    who = (f"{_article(p['age'])} {int(p['age'])}-year-old {sex}" if p.get("age") is not None
           else f"a {sex} aged {p['age_band']}")
    if p["population"] in _GENERAL:
        return f"You are {who} living in {country}."
    return f"You are {who}, a university student in {country}."


def persona_text(p, style="full"):
    # "full" adds what each sample happens to record (sleep, year of study); "core" is comparable across samples.
    pop = p["population"]
    if style == "core" or pop in SAMPLE_FILES:
        return core_text(p)
    sex = "woman" if p["female"] else "man"
    if pop in ("NHANES", "NHANES-val"):
        s = core_text(p)
        if p.get("sleep_hours") is not None:
            s += f" You usually sleep about {int(p['sleep_hours'])} hours a night on weekdays."
        return s
    year = p.get("year_of_study")
    year_txt = f" in your {_ORDINAL[int(year)]} year" if year and int(year) in _ORDINAL else ""
    if pop == "Mexico":
        return (f"You are {_article(p['age'])} {int(p['age'])}-year-old {sex}, a medical student{year_txt} "
                f"at a private university in Mexico.")
    if pop == "Bangladesh":
        return f"You are a {sex} aged {p['age_band']}, a university student{year_txt} in Bangladesh."
    raise ValueError(f"unknown population {pop!r}")
