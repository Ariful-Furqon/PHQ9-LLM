# Shared paths and dataset names for the pipeline scripts.
import os
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"  # propagate to joblib workers

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

V3, V4, V5 = ("Mendeley v3 (synthetic)", "Mendeley v4 (synthetic)",
              "Mendeley v5 (unverified)")  # v5+ describes itself as a real survey
SYNTHETIC = (V3, V4, V5)
REAL = "NHANES 18–25 y (real)"
REAL_CYCLES = {"2017-2018": "NHANES 2017–2018 (real)", "2021-2023": "NHANES 2021–2023 (real)"}


def load_all():
    from phqaudit.data import load_mendeley, load_nhanes
    return {V3: load_mendeley(3), V4: load_mendeley(4), V5: load_mendeley(5),
            REAL: load_nhanes()}
