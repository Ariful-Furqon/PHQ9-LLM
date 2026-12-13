# Plan for the GAD-7 analysis

**Purpose.** Both studies of the article use one questionnaire, the PHQ-9. This analysis asks whether the main pattern also holds for a second questionnaire, the GAD-7 (seven anxiety items, same time frame and answer options): correlations can be borrowed from other populations, severity has to be measured locally, and LLM respondents replace neither.

**Status.** Written after the results of Studies 1 and 2 were known, and before any GAD-7 result was computed. It was not part of the plan of Study 2. The article reports it as an additional, exploratory analysis with rules fixed in advance. The order is shown by the git history: this file and the code are committed before the first result.

**What was seen before this plan.** For each file: column names, answer codes, the number of complete records, and whether stored totals equal the item sums. No GAD-7 mean, item distribution, or correlation was computed or viewed. The source articles of some datasets report GAD-7 totals, so knowledge of these levels cannot be ruled out.

## Samples

All samples of Studies 1 and 2 whose files contain the seven GAD-7 items: Mexico, United Kingdom, Lithuania, Germany, Poland, China, and Indonesia. Not used: samples without GAD-7 items in our files (United States, Brazil, Bangladesh 1, Peru, Sri Lanka), with a total score only (Bangladesh 2), and Benin, which was set aside in Study 2 because of its population.

Included: seven valid answers (0-3; Germany is coded 1-4 and recoded, 0 = missing), age 18 or over, and a usable sex code where the codes are documented (not for Germany and Poland). China: only records that meet the data authors' quality flag.

**These are the same respondents as in the PHQ-9 analyses, or nearly so. The analysis tests another questionnaire, not new populations.**

## Sources

- **Donor samples:** the unweighted mean of the other six samples (each sample is the target once).
- **Local respondents:** random samples of 5, 10, 25, 50, 100, and 200, at most 20% of the target sample, 200 draws (100 draws, and sizes from 25, for correlations).
- **LLM respondents:** the three models of the article, persona only, 100 respondents per sample and model, with the settings of the main runs (temperature 1, defaults of Ollama for top-p and top-k, JSON schema 0-3, English questionnaire). Personas state age, sex where documented, student status, and country. Correlations of a model are estimated from its 700 respondents together, as in Studies 1 and 2.

**Errors:** the mean absolute difference of the 21 polychoric correlations, and the absolute difference of the mean total score (0-21).

## Hypotheses and rule

The benchmark is 25 local respondents, as in Study 2.

- **G1.** Borrowed correlations have a smaller error than correlations from 25 local respondents.
- **G2.** Borrowed correlations have a smaller error than correlations from LLM respondents.
- **G3a.** Donor samples have a larger severity error than 25 local respondents.
- **G3b.** LLM respondents have a larger severity error than 25 local respondents.

*Supported:* the mean error is in the predicted direction, and so are at least six of the seven samples. *Mixed:* only one of these holds. *Not supported:* neither. G2 and G3b count as supported only if all three models meet the rule. G2 is judged only if at least 10 item pairs are defined. The verdicts with the other benchmarks of the article (50 for G1, 10 for G3) are reported next to these.

## Not tested

Item 9 has no counterpart in the GAD-7. The comparison of the copula and the LLMs with the same local respondents (H5) is not repeated.

## Reporting

All verdicts are reported, whatever they are. If G1 or G3a is not supported, the advice of the article is limited to the PHQ-9, and this is stated in the abstract. If the pattern holds, the claim is extended to the GAD-7 only: the two questionnaires are similar in format and length and are strongly related, so this does not show that the pattern holds for questionnaires in general. If the sensitivity analysis without top-p and top-k changes a verdict for the PHQ-9, the LLM part is repeated here with those settings.

Code: `secondary/25_gad7.py`.
