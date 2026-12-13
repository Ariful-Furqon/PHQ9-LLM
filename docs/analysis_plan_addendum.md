# Addendum to the analysis plan

**Written on 13 December 2026, after the plan was committed and while the LLM answers for the six target samples were still being generated.** No error, decision, mean, item distribution, item 9 endorsement, or correlation from the target samples had been computed or viewed at this time. Only the number of finished requests had been seen. The date of this file is the date of the git commit that contains it.

The hypotheses, the benchmark of 25, the decision rules, and the code in `docs/analysis_plan.md` do not change. Everything below is reported in addition to them and is labelled as added after the plan.

## 1. The change of benchmark made support easier

The plan states that the benchmarks were changed on 12 December 2026, after the decision rules had been applied to the seven pilot samples. It does not state the direction of the change. Both changes make the hypotheses easier to support:

- **H1, from 50 to 25 local respondents.** A smaller local sample has a larger error, so borrowed correlations beat it more easily.
- **H3 and H4, from 10 to 25 local respondents.** A larger local sample has a smaller error, so other sources lose to it more easily.

In the pilot samples, the change altered the verdict for H1:

| | Original benchmark (50 for H1, 10 for H3 and H4) | Benchmark of 25 |
|---|---|---|
| H1 | **mixed**, 4 of 7 | supported, 7 of 7 |
| H3a | supported, 7 of 7 | supported, 7 of 7 |
| H3b | gpt-oss mixed (4 of 7), Llama and Qwen supported (6 and 6) | gpt-oss mixed (5 of 7), Llama and Qwen supported (6 and 7) |
| H4a | mixed, 5 of 7 | mixed, 5 of 7 |
| H4b | supported, 6 of 7 for each model | supported, 7 of 7 for each model |

**Commitment:** the paper reports the verdicts for the six target samples under the original benchmarks next to those under 25, whatever they are. If H1 is supported at 25 but not at 50, the claim is limited to samples smaller than 50.

## 2. Additional analyses of the target samples

The same analyses are run on the pilot samples first. They do not change any verdict.

1. **Baselines for H5**, with the same local respondents: independent items with local margins; the copula with borrowed correlations and local margins only (no donor margins); resampling the local respondents; and 100 real respondents compared with other real respondents. The LLM receives local respondents only, whereas the copula of H5 also receives donor correlations and donor margins. H5 therefore compares methods that receive the same local respondents, not the same total information.
2. **Constant predictor:** the same value for every sample, to show whether the LLMs add information about the differences between samples.
3. **Single draws:** the share of single local samples of 25 that are closer to the target than each other source.
4. **Effective sample size:** the number of local respondents with the same expected error as each source.
5. **Intervals:** bootstrap intervals over target samples for the differences in mean error. With six samples they are rough.
6. **Donors:** without Bangladesh 1 (past-semester time frame), and with donors of the same type only (students for students, household surveys for general populations).
7. **Shrinkage weight of the copula:** 0, 5, 10, 20, and 50 in place of 10.
8. **H2:** the item pairs scored for each model, and the same comparison with Spearman correlations.

## 3. Interpretation

- The rule "at least 5 of 6 samples" is descriptive. Under equal chances it is met with probability 0.11, so it is not a significance test.
- A local random sample is unbiased for the sample it is drawn from. Its advantage for severity and item 9 is therefore expected. The question is how large the error of the other sources is in comparison.
- The results for item 9 concern the tested models, prompts, and answer format. They may reflect safety training more than a representation of the populations.

## 4. Sampling settings of the LLMs (written after the results of the target samples were known)

**This section was written on 13 December 2026, after the verdicts for the six target samples had been computed, and before any answer with the new settings was generated.** It is a sensitivity analysis and does not change any verdict of the plan.

While the code was being checked for the supplement, we noticed that all LLM answers were drawn with the default settings of Ollama: top-k 40 and top-p 0.9. The plan states only a temperature of 1. With top-p 0.9, the least likely answers, which can together hold up to 10% of the probability, are never drawn. This can make all items more uniform, and not only item 9. It may increase the AUC of the LLMs (H5), reduce their differences between samples, and leave correlations undefined (H2).

**Analysis.** The three main models run again with temperature 1, top-p 1, and no top-k limit, on the seven pilot samples and the six target samples: 100 persona-only respondents per sample, and 100 respondents with 10 and with 50 local respondents, one draw each. Personas and local respondents are those of the first draw of the main runs. The default runs are re-analysed with the same first draw only, so that the two settings differ in nothing else but the random seeds. Code: `secondary/24_full_sampling.py`.

**Reported for both settings:** the errors for correlations, severity, and item 9; the number of defined item pairs; the range of item 9 endorsement; the slope of simulated on real means; the standard deviation of the total score; the AUC; and the verdicts of H2, H3b, H4b, and H5 under the same decision rule.

**Interpretation, fixed in advance.** If a verdict changes with full sampling, the claim is limited to the default settings, and the change is stated in the abstract or the main results. If no verdict changes but errors or AUCs become smaller, the size of the change is reported, and the statements on uniformity are worded accordingly.
