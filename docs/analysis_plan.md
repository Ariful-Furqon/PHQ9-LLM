# What must be measured locally? Simulated respondents, borrowed structure, and suicidal ideation in PHQ-9 data: a confirmatory test in six new samples

**Analysis plan, written before any PHQ-9 result from the six target samples was examined.** It is not registered in a public registry. Its date is the date of the git commit that contains it, and the analysis script refuses to open the target samples until this file and the code are committed. The paper must not describe the study as preregistered.

## Study information

### Description

Researchers who need PHQ-9 data for a population without a large survey can simulate respondents with a large language model (LLM), borrow information from other populations, or collect a small local sample. We ask which of these sources is adequate for each part of the data: the correlations between items, overall severity, and the prevalence of suicidal ideation (item 9).

In a pilot with seven real samples from six countries, inter-item correlations could be borrowed from other populations about as accurately as they could be estimated from 100 local respondents. Severity and item 9 could not be borrowed reliably, and on average three open-weight LLMs estimated them less accurately than five local respondents did. The pilot was exploratory: its analysis rules were fixed after part of the results had been seen. This study tests the same claims in six samples whose PHQ-9 results we have not examined.

### Hypotheses

"Error" is the absolute difference from the value in the full target sample. The decision rule for every hypothesis is given under *Inference criteria*.

| | Hypothesis | Pilot result |
|---|---|---|
| **H1** | Inter-item correlations borrowed from the seven pilot samples have a smaller error than correlations estimated from 25 local respondents. | 0.10 vs 0.19 |
| **H2** | Borrowed correlations have a smaller error than correlations from LLM-simulated respondents, for each LLM. | 0.10 vs 0.26–0.34 |
| **H3** | Other populations and LLMs are not reliable sources for the mean PHQ-9 total: the pilot-sample average (H3a) and each LLM's simulated respondents (H3b) have a larger error than 25 local respondents. | 3.9 and 2.7–3.0 vs 0.9 |
| **H4** | Other populations and LLMs are not reliable sources for the prevalence of item 9 ≥ 1: the pilot-sample average (H4a) and each LLM's simulated respondents (H4b) have a larger error than 25 local respondents. | 19.6 and 25.9 vs 6.2 percentage points |
| **H5** | Given the same 10 or 50 local respondents, a Gaussian copula with borrowed correlations produces response patterns closer to the real data than each LLM does. | Classifier AUC 0.63 and 0.61 vs 0.86–0.95 |

The same benchmark of 25 local respondents is used in H1, H3, and H4. It is a sample that a small local pilot study could collect. An earlier draft used 50 respondents for H1 and 10 for H3 and H4. We changed this on 12 December 2026, after applying the decision rules below to the pilot samples and before examining any results from the target samples.

With the benchmark of 25, the same rules applied to the seven pilot samples (requiring 6 of 7) give:

| | Verdict in the pilot | Samples in the predicted direction |
|---|---|---|
| H1 | supported | 7 of 7 |
| H2, all models | supported | 7 of 7 |
| H3a | supported | 7 of 7 |
| H3b | Qwen and Llama supported, gpt-oss **mixed** | 7, 6, and 5 of 7 |
| H4a | **mixed** | 5 of 7 |
| H4b, all models | supported | 7 of 7 |
| H5, all comparisons | supported | 7 of 7 |

We therefore do not expect every part of H3 and H4 to be supported. A source can be accurate by chance in some populations, which is why the claim is about reliability.

Two parts are the most likely to fail. One is H4b. The LLMs gave item 9 ≥ 1 in 0% of persona-only simulations in the pilot, so their error equals the real prevalence. In a population where that prevalence is low, 0% can be closer than the estimate from a small local sample. The other is H4a, which was already mixed in the pilot.

## Design plan

**Study type.** Observational study using existing public data, and computational simulation. No new data are collected from people.

**Blinding.** Not applicable to participants. The authors' knowledge of the data is described under *Existing data*.

**Study design.** Each target sample is treated as a new population. Three kinds of source try to reproduce its PHQ-9 data:

1. **Borrowed:** information from the seven pilot samples only.
2. **LLM:** respondents simulated from age, sex, student status, and country, with or without local answer sheets in the prompt.
3. **Local:** a random sample of *n* respondents from the target sample itself.

**Randomization.** All random draws use fixed seeds set in the code.

## Sampling plan

### Existing data

The data exist and were downloaded before this plan was completed, but their PHQ-9 results have not been analysed.

### Explanation of existing data

All target datasets are public and were downloaded on 12 December 2026. Before committing this plan we examined only:

- column names, number of complete records, response codes, and the distribution of sex and range of age;
- whether the stored PHQ-9 total, where present, equals the sum of the items;
- pass or fail, without the values, on two authenticity checks: Cronbach's alpha between 0.70 and 0.95, and fewer than 5% duplicated rows.

We have not computed or viewed PHQ-9 means, item distributions, item 9 prevalence, or correlations in these datasets. An AI assistant (Claude, Anthropic) ran these checks and helped to draft this plan and the code.

None of the four authors had read published PHQ-9 results from any of these six datasets when the plan was completed. The AI assistant read parts of the dataset descriptions to check the sampling and coding; these did not include PHQ-9 results.

### Data sources

**Target samples** (adults aged 18 and over)

| Sample | Source | Population and mode | Complete PHQ-9 records, before the age and sex exclusions |
|---|---|---|---|
| Peru | ENDES 2024, INEI, module 1640, file CSALUD01 | National household survey, interview | 31,452 |
| Germany | Zenodo 10.5281/zenodo.24141158 | Students at Leipzig University, online, 2025 | 2,619 |
| Poland | Harvard Dataverse 10.7910/DVN/0NP102 | General population, online, COVID-19 lockdown | 1,115 |
| China | Zenodo 10.5281/zenodo.24198865 | Working adults aged 18–60 in Jiaozuo and Tianjin, online, 2026 | 939 |
| Sri Lanka | figshare 10.6084/m9.figshare.29554325 | Tamil-speaking areas, validation study | 898 |
| Indonesia | figshare 10.6084/m9.figshare.20768320 | Jakarta, COVID-19 booster vaccination programme, 2022 | 356 |

**Donor samples** (fixed, already analysed in the pilot): NHANES 2017–2023 (United States), PNS 2019 (Brazil), Mexico, United Kingdom, Lithuania, and two Bangladeshi student samples. Their data, age limits, and processing stay exactly as in the pilot. Most donors are aged 18–30, whereas the target samples cover all adult ages; this makes H1 a harder test.

### Sample size and rationale

Six target samples were chosen because they were the open item-level PHQ-9 datasets we found that came from countries outside the pilot, covered adults, and had more than 350 complete records. Two further datasets were set aside for small size or population: Malaysia (310) and Benin (458, of whom 83 had been affected by leprosy). All six targets will be reported. None will be dropped because of its results.

Per LLM we generate:

| Run | Requests |
|---|---|
| Persona only: 100 simulated respondents × 6 samples | 600 |
| With local answer sheets: 100 respondents × 5 draws × 2 sizes (*n* = 10, 50) × 6 samples | 6,000 |
| Direct question about the population: 20 repeats × 6 samples | 120 |

**Stopping rule.** Generation stops when all requests are complete. Invalid outputs are not replaced. If fewer than 95% of a model's outputs are valid in any run, this is reported and that model's results are marked as incomplete.

## Variables

### Data preparation

| Sample | Rule |
|---|---|
| Peru | Map items 1–9 to QS700A, B, C, D, E, I, F, G, H. **The order differs from the standard PHQ-9:** H is suicidal ideation and I is feeling bad about oneself. Response options are worded as day ranges (1–6, 7–11, 12 or more). |
| Germany | Items are coded 1–4, with 0 for missing; subtract 1. |
| China | Keep records with `include == 1`, the data authors' own quality flag. |
| All | Keep records with nine valid answers, age 18 or over, and, where the sex codes are documented, sex recorded as man or woman, because the persona text needs it. The number excluded is reported. |

Sex codes: Peru 1 = man, 2 = woman; Indonesia 1 = man, 2 = woman; China 1 = man, 2 = woman; Sri Lanka M/F. The sex codes for Germany (1, 2, 3) and Poland (0, 1) are not documented in the files. For these two samples the persona text omits sex, and no record is excluded on sex.

Survey weights are not used. The target is the set of respondents in each file, not the national population.

### Sources

**Borrowed correlations and margins.** The unweighted mean of the seven donor samples' polychoric correlation matrices, and the unweighted mean of their item response proportions. Both are fixed before any target sample is analysed.

**LLM respondents.** Three open-weight models run locally with Ollama: `qwen2.5:7b-instruct-fp16`, `llama3.1:8b-instruct-fp16`, and `gpt-oss:20b` (reasoning effort low). Temperature is 1.0 and a JSON schema limits each answer to 0–3. Model digests are stored. Prompts are in English and the same as in the pilot. Personas take the age and sex of randomly drawn respondents of the target sample, for example "You are a 34-year-old woman living in Peru." German personas add "a university student".

**LLM with local data.** The same prompt plus the answer sheets of *n* local respondents, one per line.

**LLM asked directly.** The model estimates the mean total, the percentage with a total of 10 or more, and the percentage with item 9 ≥ 1 for the described group. Secondary analysis only.

**Local respondents.** Simple random samples without replacement of *n* = 5, 10, 25, 50, 100, and 200. A size is used only when it is at most 20% of the target sample, because the reference value includes the drawn respondents. For Indonesia the largest size is therefore 50.

**Copula with borrowed correlations.** A Gaussian copula with the borrowed correlations and local item margins. The margins are shrunk toward the borrowed margins with a weight equal to 10 respondents.

### Outcome measures

1. **Correlation error:** mean absolute difference from the full target sample's polychoric correlations over the 36 item pairs.
2. **Severity error:** absolute error of the mean total score (0–27).
3. **Item 9 error:** absolute error of the percentage with item 9 ≥ 1, in percentage points.
4. **Similarity of response patterns (H5):** cross-validated AUC of a classifier that separates real from generated respondents, as implemented in `phqaudit.distance.c2st_auc`. A value of 0.5 means indistinguishable. Every generator produces 100 respondents, because this measure depends on sample size.

For H5, the first 50 respondents of each random permutation are available for calibration and up to 800 of the remaining respondents are used for evaluation. The LLM and the copula receive the same calibration respondents.

## Analysis plan

### Statistical models

Each error is first averaged over random draws within a target sample, and then over the six samples with equal weight.

- **Severity and item 9:** 200 draws for each local sample size.
- **Correlations:** 100 draws for each local sample size from 25 upward.
- **H5:** 5 draws for each of *n* = 10 and 50.

**LLM correlations (H2).** As in the pilot, one correlation matrix per model is computed from all persona-only simulations pooled over the six samples (600 respondents).

**Undefined correlations.** A correlation is undefined when an item does not vary. In H1 and H2, the two sources are compared only on pairs defined for both. The number of undefined pairs is reported. If fewer than 10 of the 36 pairs remain for a model, H2 is not evaluable for that model and is reported as such. In the pilot this comparison used all 36 pairs for the borrowed matrix.

### Inference criteria

No p-values are used, because six samples give little basis for population inference. For each comparison we look at (a) the mean error over the six samples and (b) the number of samples in which the predicted source wins.

| Outcome | Rule |
|---|---|
| **Supported** | The mean is in the predicted direction **and** at least 5 of the 6 samples agree |
| **Mixed** | Only one of these two conditions holds |
| **Not supported** | Neither holds |

For reference, if each source were equally likely to win in each sample, 5 or more agreements out of 6 would occur with probability 0.11.

- H2, H3b, and H4b are judged separately for each LLM. A hypothesis is called supported overall only if it is supported for **all three** models.
- H5 is judged separately for each LLM and each *n*, and is called supported overall only if all six comparisons are supported.
- H3 and H4 are called supported overall only if both parts (a and b) are supported.
- All comparisons are reported, with the result for each sample and the 2.5th to 97.5th percentile range over draws where draws exist.

**Consequences for the main claim.** The claim that correlations can be borrowed requires H1. The claims that severity and item 9 cannot be obtained reliably without local data require H3 and H4, respectively. If only some sources fail, the claim is limited to those sources, and the samples in which a source was accurate are named. The claim that LLMs are not an adequate substitute requires H2, H3b, H4b, and H5. A part that is not supported is withdrawn or restricted in the paper, whatever the pilot showed.

### Secondary analyses

1. The smallest local sample size whose mean error is below that of each source, for each outcome ("local-respondent equivalent").
2. LLM estimates from the direct question, for severity and item 9, compared with the same local sample sizes.
3. Error of the percentage with a total of 10 or more.
4. Severity and item 9 errors of the LLMs and the copula when both receive 10 or 50 local respondents.
5. Whether each model's persona-only item 9 prevalence is below half the real prevalence in each sample.

### Sensitivity analyses

1. Target samples restricted to ages 18–30, the range closest to the donors. The LLM simulations are not repeated, so this covers H1, H3a, and H4a only.
2. The two Bangladeshi donor samples averaged into one, so that each donor country has equal weight.
3. Results with each target sample left out in turn.

### Larger model (secondary)

We also run one larger model, `qwen2.5:32b`, in the 4-bit version distributed by Ollama. In a speed test on pilot samples it ran fully on the GPU at about 3–7 seconds per request. It comes from the same family as the 7B model, which helps to separate model size from model family. It receives the persona-only run, and the local-data run with *n* = 50 and 2 draws. It is reported separately and does not change the decisions above. On the seven pilot samples (3,640 requests, all valid, finished 13 December 2026) the larger model was not better than the smaller ones. Its simulated respondents had a mean severity error of 4.0 points, against 2.7–3.0 for the three main models, and item 9 was 0% in every sample. With 50 local respondents in the prompt, its mean C2ST AUC was 0.92, against 0.59 for the copula with borrowed correlations, and its errors were 5.7 points for severity and 25.2 percentage points for item 9. Under the decision rule it would support H2, H3b, H4b, and H5 (6 of 7 samples for H3b, 7 of 7 for the others). Because the larger model is 4-bit and the 7B model is 16-bit, the comparison between them does not isolate model size.

### Data exclusion and missing data

No exclusions beyond those under *Data preparation*. Records with any missing PHQ-9 item are removed; nothing is imputed.

### Exploratory analyses

Anything not described here is labelled exploratory. This includes the sensitivity of item 9 to prompt wording, which was tested only on pilot samples. That test was completed on 12 December 2026 with three pilot samples (NHANES, Lithuania, Bangladesh). Across nine prompt variants that did not state a respondent's severity, the simulated prevalence of item 9 ≥ 1 ranged from 0% to 75%, against real values of 9%, 30%, and 62%. Only 1 of 26 combinations of model and variant ordered the three samples correctly. H4b therefore concerns the base prompt only, and a result for H4b does not extend to other prompts.

## Other

### Differences from the pilot

- Donor samples are fixed and separate from the targets. In the pilot, each sample was predicted from the other samples.
- Targets include all adults. Pilot samples were limited mainly to ages 18–30.
- Five draws instead of two for the LLM with local data.
- H1 and H2 compare sources on the same item pairs.
- In H5, the copula uses the mean of the donor samples' correlation matrices and response proportions. The pilot used the correlations and margins of one pooled donor data set.

### Known limitations

- Country is confounded with population type, year, survey mode, and language of administration. Claims are about samples, not countries.
- Local respondents are drawn at random from the target sample. A convenience sample in the field would probably be less accurate.
- The target samples are not probability samples, apart from ENDES Peru and possibly Poland, whose authors describe their sample as representative.
- All LLM prompts are in English, and one prompt format is used.
- The JSON schema forces an answer. Without it, Llama refused all 300 requests in the pilot, citing safety, so its results describe constrained output.
- The LLMs may have seen published results from these populations during training.

### Data and code

The analysis is implemented in `scripts/sources/22_confirmatory.py` and `phqaudit/heldout.py`. The code is in the project repository, https://github.com/Ariful-Furqon/PHQ9-LLM. Each run stores the commit it used in `provenance.jsonl`. The analysis code was tested on pilot samples first. Raw LLM outputs will be shared, except for prompts that contain real respondents' answer sheets. The target datasets are cited rather than redistributed. ENDES is offered by INEI for free download; we found no explicit licence on its microdata page on 12 December 2026, so the file is not shared in any form.

### Deviations

Any change after the first run on the target samples is listed in the paper with its date and reason.

---

**Note added after the analysis.** The code folder `phqaudit` named in this plan was later renamed to `phqsources`, and code that this study did not use was removed. Nothing else in this plan was changed; the git history holds the original version.
