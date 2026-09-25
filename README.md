# phqaudit

Code for *Beyond accuracy: label leakage and data validity in machine-learning
classification of PHQ-9 depression severity* (manuscript in preparation).

Machine-learning studies that classify depression severity from PHQ-9 responses
often report accuracies near 100%. This repository audits why:

1. **Scoring-rule leakage.** PHQ-9 severity labels are a fixed function of the
   item sum, so predicting them from the items is tautological: the published
   scoring rule is already 100% accurate.
2. **Data validity.** A reused public dataset (Mendeley "PHQ-9 Student
   Depression Dataset", doi:10.17632/kkzjk253cy) describes itself as synthetic in
   versions 1–4 and as a supervised survey from version 5. In every version with
   item scores, item 9 (thoughts of death or self-harm) is endorsed as often as the
   other items at the same overall severity, which no real sample shows (eight NHANES
   cycles, students in Mexico and Bangladesh), and the
   record's content changed between versions under the same DOI.
3. **Consequences on real data.** Using real PHQ-9 responses from NHANES
   (ages 18–25, n = 1,238), models trained on the public dataset misestimate
   screening performance and overestimate risk, and no model meaningfully beats
   the PHQ-2 sum score.

The `phqaudit` package works for any Likert questionnaire dataset
(PHQ-9, GAD-7, DASS, ...).

## Quick start

```bash
pip install -r requirements.txt   # or requirements-lock.txt for the exact versions used
python run_all.py          # download data and run all analyses (~8 min)
python -m pytest tests     # unit tests for the audit toolkit
```

## Using the toolkit on your own data

```python
from phqaudit import fidelity_report, audit_labels

rep = fidelity_report(df[items], sensitive_item=8)  # 8 = PHQ-9 item 9 (0-based)
print(rep["flags"])        # e.g. "alpha < 0.7; endorsement_cv < 0.1"

audit_labels(items=df[items], labels=df["severity"], stored_score=df["total"])
# stored_label_equals_rule == 1.0  -> labels come from the scoring rule (leakage)
```

| Check | Function | Warning sign |
|---|---|---|
| Internal consistency | `fidelity.cronbach_alpha` | α < 0.70 |
| Item covariance | `fidelity.interitem_correlations` | mean r < 0.15 |
| Factorability | `fidelity.kmo`, `fidelity.bartlett_sphericity` | KMO < 0.60; Bartlett p > 0.05 |
| Common factor | `fidelity.parallel_analysis` | 0 factors retained |
| Item marginals | `fidelity.endorsement_profile`, `fidelity.cochran_q` | endorsement CV < 0.10; equal rates not rejected |
| Hard item at equal severity | `fidelity.conditional_endorsement` | PHQ-9 item 9 endorsed ≥ 0.8 × other items within rest-score strata |
| Ordinal structure | `fidelity.polychoric_matrix`, `fidelity.standardized_alpha` | polychoric r and ordinal α |
| Scoring-rule leakage | `leakage.sum_threshold_accuracy`, `leakage.rule_agreement` | ≈ 1.0 |
| Any linear rule of the items | `leakage.label_determinism` | linear-rule accuracy ≈ 1.0 |
| Stored score vs answers | `leakage.response_score_consistency` | CV R² ≪ 1 |

## Layout

```
phqaudit/        audit toolkit (data loaders, fidelity, leakage, modeling, plots)
scripts/
  01_download_data.py       Mendeley v1–v5, NHANES, Figshare controls, verified against checksums.csv
  02_audit_datasets.py      fidelity and label audit tables, Figs 1–3
  03_leakage_replication.py leaky five-class protocol, Fig 4
  04_screening_transfer.py  screening with and without target-input overlap, transfer, calibration, Fig 5
  05_controls.py            real (NHANES 2005-2023, Mexico, Bangladesh) and simulated controls
tests/           unit tests
run_all.py       runs scripts 01–05 in order
```

`data/`, `results/` and `figures/` are created by the pipeline and are not tracked.

## Data

The datasets are **not redistributed** in this repository. `scripts/01_download_data.py`
fetches them from their original sources and checks each file against the SHA-256
values in `checksums.csv`, which identify the exact files analysed in the paper.
A warning means the source has changed since then.

- Miraz, M. A. I. A. (2025). *PHQ-9 Student Depression Dataset*, versions 1–6
  (version 6 re-uses the version 5 file). Mendeley Data.
  https://doi.org/10.17632/kkzjk253cy
- CDC/NCHS. *National Health and Nutrition Examination Survey*: DPQ and DEMO files for
  cycles 2005–2006 to 2021–2023, SLQ for 2017–2018 and 2021–2023. Public domain.
  https://wwwn.cdc.gov/nchs/nhanes/
- López Tavera, J. C. & García, D. (2018). *Mental health data of 776 Mexican medical
  students*. Figshare, CC BY 4.0. https://doi.org/10.6084/m9.figshare.1305817.v3
- Syeed, M. et al. (2024). *MHP (Anxiety, Stress, Depression) Dataset of University
  Students* (file Depression.csv). Figshare, CC BY 4.0.
  https://doi.org/10.6084/m9.figshare.25771164.v1

NHANES analyses are unweighted; they describe model behaviour on real responses,
not population prevalence.

## License

MIT for the code. Datasets remain under their original terms.
