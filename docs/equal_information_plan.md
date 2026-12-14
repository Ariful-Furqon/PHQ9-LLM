# Plan: equal donor information for the copula and the LLMs

**Written after the results of Studies 1 and 2 and of the GAD-7 analysis were known, at the suggestion of a co-author, and before any LLM answer with donor information was generated.** The analysis is exploratory and changes no earlier verdict.

## Question

In H5, the copula and the LLM received the same local respondents, but only the copula also received donor information. Its advantage could come from the method or from the additional information. Already known when this plan was written: the results of H5, of the copula with local margins and borrowed correlations, and of independent items with local margins only. An early version of a copula fitted to local respondents only had also been run on the seven samples of Study 1, with another estimator.

## Design

Two methods (copula, LLM) by two levels of information, with the same 10 or 50 local respondents, in all 13 samples:

| | Local respondents only | Local respondents and donor information |
|---|---|---|
| Copula | new: local margins and local correlations | as in H5 |
| LLM | as in H5 | new: the donor information is added to the prompt |

- **Donor information.** The LLM receives the numbers that the copula uses: the mean percentage of each answer to each item, and the mean polychoric correlation of each item pair, over the same donor samples. The prompt also states the weight that the copula gives to the donor percentages, namely that of 10 respondents.
- **Copula with local respondents only.** Margins are the local proportions without smoothing. Correlations are local Spearman correlations, converted with 2 sin(pi r / 6) and averaged with their own mean over the item pairs, which has the weight of 10 respondents. Undefined correlations are replaced by that mean. Nothing comes from the donors, and no value is tuned.
- **LLM runs.** The three main models, the default sampling settings of the main runs, the personas and local respondents of the first draw, 100 respondents for each sample and size (2,600 requests per model).
- All four cells use the first draw and the same unseen respondents for evaluation. The comparison with local respondents only is repeated with all draws of the main runs.

## Comparisons

For each model, size, and study, with the classifier AUC as the outcome and the decision rule of Study 2 (mean in the predicted direction and at least 6 of 7 or 5 of 6 samples):

- **E1**, local respondents only: the copula has a lower AUC than the LLM.
- **E2**, local respondents and donor information: the copula has a lower AUC than the LLM.

Also reported: the change in AUC that donor information brings to each method, and the errors for severity and item 9 in all four cells.

## Interpretation, fixed in advance

- E1 and E2 supported: the advantage of the copula does not depend on its additional information.
- E2 supported but not E1: the copula needs the donor information to do better; the claim is limited to this case.
- E1 supported but not E2: the advantage in H5 is at least partly due to information, and the claim in the article is restricted.
- Neither supported: the claim that the copula is better is withdrawn for that size.

The result concerns one way of showing donor information to an LLM. Other formats could work better.
