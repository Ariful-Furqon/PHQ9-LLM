# Comparing large language models, donor samples, and small local samples as sources of questionnaire data using the PHQ-9

Code for a study of three ways to obtain item-level PHQ-9 data for a population
that has no large survey: simulate respondents with a large language model (LLM),
borrow information from other populations, or measure a small local sample
(manuscript in preparation).

The study compares these sources for each part of the data: the correlations between
items, overall severity, and the prevalence of suicidal ideation (item 9).

**Authors:** Muhammad Ariful Furqon, Aida Nur Azizah, Rizky Alfanio Atmoko,
Prismahardi Aji Riyantoko

## Parts of the project

| Part | Question | Scripts |
|---|---|---|
| **Study 1: sources, pilot** | Which parts of PHQ-9 data can be borrowed, simulated, or must be measured? Seven samples from six countries. | `scripts/sources/` (14–20) |
| **Study 2: sources, new samples** | Do the pilot results hold in six further samples? Rules fixed in [docs/analysis_plan.md](docs/analysis_plan.md). | `scripts/sources/22_confirmatory.py` |
| **GAD-7** | Do the main results hold for a second questionnaire? Rules fixed in [docs/gad7_plan.md](docs/gad7_plan.md). | `secondary/25_gad7.py`, `secondary/27_gad7_full_sampling.py` |
| **When to borrow** | Break-even point between borrowing and measuring: formula and simulation. | `secondary/26_when_to_borrow.py` |
| **Supplement: repair** | Can a knowledge graph or fine-tuning fix LLM respondents? | `scripts/kg_repair/` (06–13) |
| **Audit** (not part of the article) | Item-level checks of a public PHQ-9 dataset that is described as synthetic in its first versions and as a survey in later ones. | `scripts/audit/` (02–05) |

`scripts/01_download_data.py` fetches the data. `scripts/21_literature_search.py` is an early
literature search that is not part of the article. Script numbers follow the order in which
the work was done.

Other folders: `phqaudit/` is the Python package and `tests/` holds the unit tests.
`secondary/` holds the sensitivity analyses described in
[docs/analysis_plan_addendum.md](docs/analysis_plan_addendum.md) and the two analyses listed above.
`data/`, `results/`, and `figures/` are created locally and are not in the repository.

## Quick start

The audit needs only the basic packages:

```bash
pip install -r requirements.txt     # or requirements-lock.txt for the exact versions used
python run_audit.py                 # download the data and run the audit (~8 min)
```

The other parts use the packages in `requirements-llm-lock.txt`. Generating LLM respondents
also needs [Ollama](https://ollama.com) and a GPU (an RTX 5090 Laptop with 24 GB was used).

```bash
pip install -r requirements-llm-lock.txt
python -m pytest tests
python scripts/sources/15_decisive_tests.py run --models qwen2.5:7b-instruct-fp16
python scripts/sources/22_confirmatory.py flow    # exclusions per new sample
```

The usage of each script is given in the comment at its top. `22_confirmatory.py` does not
open the new samples until the analysis plan and code are committed.

## Simulating data from a small local sample

`borrow_copula.py` is the method that the article recommends when only a few local
respondents can be reached and complete answer patterns are needed. It takes the item
margins mainly from the local sample and the correlations from other populations (donors).
The file needs only numpy, pandas, and scipy and can be copied into any project.

```bash
python borrow_copula.py examples/local_sample_simulated.csv --donors examples/phq9_donors.json --n 500 --out simulated.csv
```

```python
from borrow_copula import check, load_donors, simulate, summarize

donors = load_donors("examples/phq9_donors.json", exclude=["Indonesia"])  # leave out your own country
check(local[items], donors)                       # do the local correlations contradict the borrowed ones?
data = simulate(local[items], donors, n=500, seed=1)

donors = [summarize(df1[items]), summarize(df2[items])]  # your own donors, also for other questionnaires (set levels)
```

- Answers are coded from 0, with the items in the same order in every sample.
- `examples/phq9_donors.json` holds the correlations and answer proportions of the 13 samples
  of the article, without individual answers. The article used the seven samples of Study 1 as
  donors for Study 2. `examples/local_sample_simulated.csv` is simulated.
- The output is synthetic. Report severity and item percentages from the local sample itself.
- The method was tested with real data for the PHQ-9. `check` was evaluated in a simulation: with 25
  local respondents it finds about half of the cases in which borrowing fails. A small `p_value` means that the populations differ, not that correlations from
  the small local sample are the better estimate.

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

## Data

The datasets are **not redistributed** in this repository. `scripts/01_download_data.py`
fetches the files for the audit and Study 1 from their original sources and checks each one
against the SHA-256 values in `checksums.csv`, which identify the exact files analysed.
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
- Akram, U. et al. (2023). United Kingdom students. Figshare, file not redistributed.
  https://doi.org/10.6084/m9.figshare.24052236
- Lithuanian students (2022). PLOS ONE, S1 Dataset, CC BY 4.0.
  https://doi.org/10.1371/journal.pone.0263027
- Bangladeshi students, second sample (2022). PLOS ONE, supplementary dataset, CC BY 4.0.
  https://doi.org/10.1371/journal.pone.0269634
- IBGE. *Pesquisa Nacional de Saúde 2019* (Brazil). Public microdata.
  https://ftp.ibge.gov.br/PNS/2019/Microdados/
- Young women in western Kenya (supplementary sample). Dryad, CC0, manual download.
  https://doi.org/10.5061/dryad.6q573n6b9

The six samples of Study 2 (Peru, Germany, Poland, China, Sri Lanka, Indonesia) are listed
with their sources in [docs/analysis_plan.md](docs/analysis_plan.md). They are downloaded by
hand into `data/heldout/`.

Analyses are unweighted. They describe the respondents in each file, not national populations.

## License

MIT for the code. Datasets remain under their original terms.
