# Compare LLM samples, baselines and Mendeley anchors with real data. Usage: 08_evaluate_synthetic.py --run pilot
import argparse
from collections import Counter

import numpy as np
import pandas as pd
from _common import RESULTS

from phqaudit import baselines, distance
from phqaudit.data import ITEMS, NHANES_EXTRA, load_external, load_mendeley, load_nhanes
from phqaudit.fidelity import fidelity_report
from phqaudit.llm import parse, providers

FIDELITY_COLS = ["alpha", "mean_interitem_r", "poly_mean_r", "pa_factors", "endorsement_cv",
                 "sensitive_relative", "conditional_sensitive_ratio"]


def real_eval(population):
    return load_nhanes() if population == "NHANES" else load_external(population)


def parse_cache(lines):
    rows, status = [], Counter()
    for line in lines:
        meta = {"model": line["model"], "arm": line["arm"], "population": line["population"], "rep": line["rep"]}
        if line.get("error"):
            status[(meta["model"], meta["arm"], meta["population"], "error")] += 1
            continue
        if line["arm"] == "A0":
            got = parse.parse_rows(line["response"])
            status[(meta["model"], meta["arm"], meta["population"], "rows_returned")] += len(got)
            status[(meta["model"], meta["arm"], meta["population"], "rows_requested")] += line["rows"]
            rows += [{**meta, **s, "status": "ok"} for s in got]
            continue
        scores, st = parse.parse_items(line["response"])
        status[(meta["model"], meta["arm"], meta["population"], st)] += 1
        dist = parse.item_distributions(line.get("logprobs"))
        q9 = dist.get("q9", {})
        rows.append({**meta, **scores, "status": st, "persona_id": line["persona_id"],
                     "attempt": line.get("attempt", 1),
                     "female": line["persona"]["female"], "q9_digit_mass": q9.get("digit_mass"),
                     "q9_p0": q9["p"][0] if q9 else None,
                     "entropy_mean": np.mean([-(np.array(d["p"]) * np.log2(np.clip(d["p"], 1e-12, 1))).sum()
                                              for d in dist.values()]) if dist else None})
    return pd.DataFrame(rows), status


def evaluate(name, x, real, kind, extra=None):
    rep = fidelity_report(x, n_boot=0, sensitive_item=8)
    out = {"sample": name, "kind": kind, **{c: rep.get(c) for c in FIDELITY_COLS},
           "total_mean": x.sum(1).mean(), "phq_ge10": (x.sum(1) >= 10).mean(),
           "q9_endorsed": (x[:, 8] > 0).mean(), **distance.compare(real, x)}
    return {**out, **(extra or {})}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    raw_dir = RESULTS / "llm_raw" / args.run
    lines = [l for f in sorted(raw_dir.glob("*.jsonl")) for l in providers.read_cache(f)]
    df, status = parse_cache(lines)

    rows = []
    source = load_nhanes(cycles=NHANES_EXTRA, with_sleep=False)[ITEMS].to_numpy()
    for pop in sorted(df["population"].unique()):
        real = real_eval(pop)[ITEMS].to_numpy()
        n_ref = int(df[(df.population == pop)].groupby(["model", "arm", "rep"]).size().median())
        # references: an independent real sample (NHANES source cycles) and baselines fitted to it
        ref = source[np.random.default_rng(0).choice(len(source), min(n_ref, len(source)), replace=False)]
        rows.append(evaluate(f"NHANES 2005-2016 (real, n={len(ref)})", ref, real, "real reference"))
        for code, (label, cls) in baselines.BASELINES.items():
            rows.append(evaluate(f"{code} {label}", cls(source).sample(n_ref, seed=1), real, "baseline"))
        for v in (3, 4):
            m = load_mendeley(v)[ITEMS].to_numpy()
            rows.append(evaluate(f"Mendeley v{v} (synthetic anchor)", m, real, "anchor"))
        for (model, arm, rep), g in df[df.population == pop].groupby(["model", "arm", "rep"]):
            if arm == "A0":
                first = final = g
                n_req = status[(model, arm, pop, "rows_requested")]
            else:
                first = g[g.attempt == 1]
                # final answer per persona: the first attempt if complete, else the retry
                final = (g.assign(_bad=g.status != "ok").sort_values(["persona_id", "_bad", "attempt"])
                         .drop_duplicates("persona_id"))
                n_req = len(first)
            ok = final[final.status == "ok"]
            extra = {"population": pop, "model": model, "arm": arm, "rep": rep,
                     "n_requested": n_req, "n_valid": len(ok),
                     "invalid_first_attempt": (first.status != "ok").mean() if arm != "A0" else np.nan,
                     "invalid_after_retry": (final.status != "ok").mean() if arm != "A0" else 1 - len(ok) / n_req,
                     "q9_missing": final["q9"].isna().mean() if arm != "A0" else np.nan,
                     "q9_digit_mass": ok.get("q9_digit_mass", pd.Series(dtype=float)).mean(),
                     "answer_entropy_bits": ok.get("entropy_mean", pd.Series(dtype=float)).mean()}
            if len(ok) < 20:
                rows.append({"sample": f"{model} {arm}", "kind": "llm", **extra})
                continue
            rows.append(evaluate(f"{model} {arm}", ok[ITEMS].to_numpy().astype(int), real, "llm", extra))
        rows.append(evaluate(f"{pop} evaluation sample (real)", real, real, "real target"))

    out = pd.DataFrame(rows)
    path = RESULTS / f"llm_{args.run}_metrics.csv"
    out.to_csv(path, index=False)
    show = ["sample", "n_syn", "invalid_first_attempt", "invalid_after_retry", "total_mean", "phq_ge10", "alpha",
            "conditional_sensitive_ratio", "c2st_auc", "matched_sep_auc", "variation_ratio",
            "residual_corr_similarity", "syn_endorse_all_1_8", "real_endorse_all_1_8", "answer_entropy_bits"]
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(out[[c for c in show if c in out]].to_string(index=False))
    print(f"\nSaved {path}")
