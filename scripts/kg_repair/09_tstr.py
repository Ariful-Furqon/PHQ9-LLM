# Train on synthetic, test on real (TSTR) for two leakage-free tasks. Usage: 09_tstr.py --run pilot [--all-models]
import argparse

import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import RESULTS

from phqaudit import baselines
from phqaudit.data import (DATA_DIR, EXTERNAL_FILES, ITEMS, NHANES_EXTRA, load_external, load_mendeley,
                           load_nhanes, rest_binary)
from phqaudit.llm import samples
from phqaudit.llm.personas import demographics
from phqaudit.modeling import bootstrap_auc_ci, calibration_stats, phq2_rule, transfer, unweighted_lr

REST_CUTOFF = 8  # as in the audit study (04_screening_transfer.py)
MIN_EVENTS = 5   # fewer positives or negatives in a training set -> not fitted


def t1_target(df):
    return rest_binary(df, REST_CUTOFF)


def t2_target(df):
    return (df["q9"] >= 1).astype(int).to_numpy()


def tasks(population):
    demo = ["age", "female"] if population in ("NHANES", "Mexico") else ["female"]
    return {"T1 items 3-9 >= 8 from PHQ-2": (["q1", "q2"] + demo, t1_target),
            "T2 item 9 >= 1 from items 1-8": (ITEMS[:8] + demo, t2_target)}


def real_test(population):
    if population == "NHANES":
        return load_nhanes()
    d = load_external(population)
    if population == "Mexico":  # load_external drops age; take it from the persona demographics file
        raw = pd.read_csv(DATA_DIR / EXTERNAL_FILES["Mexico"], encoding="utf-8-sig")
        d["age"] = raw.loc[raw[[f"phq{i}" for i in range(1, 10)]].notna().all(1), "age"].to_numpy()
    return d


def with_demographics(items, population, seed):
    # Attach demographics drawn independently of the items (A0 rows and baselines carry none).
    d = demographics(population).reset_index(drop=True)
    pick = d.iloc[np.random.default_rng(seed).integers(0, len(d), len(items))].reset_index(drop=True)
    out = pd.DataFrame(np.asarray(items, dtype=int), columns=ITEMS)
    out["female"] = pick["female"].to_numpy().astype(int)
    out["age"] = pd.to_numeric(pick["age"], errors="coerce").to_numpy()
    return out


def baseline_by_sex(cls, source, n, population, seed):
    # Fit each baseline separately for women and men, so sex keeps its relation to the items.
    share_f = source["female"].mean()
    parts = []
    for female, m in ((1, round(n * share_f)), (0, n - round(n * share_f))):
        s = source[source["female"] == female]
        x = cls(s[ITEMS].to_numpy()).sample(m, seed=seed + female)
        part = pd.DataFrame(x, columns=ITEMS)
        part["female"] = female
        part["age"] = s["age"].to_numpy()[np.random.default_rng(seed).integers(0, len(s), m)]
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def fit_and_score(train, test, features, target, all_models):
    y_tr, y_te = target(train), target(test)
    if min(y_tr.sum(), (1 - y_tr).sum()) < MIN_EVENTS:
        return [{"model": "Logistic regression (unweighted)", "skipped": f"{int(y_tr.sum())} events in training"}]
    train, test = train.dropna(subset=features), test
    prob = unweighted_lr().fit(train[features], target(train)).predict_proba(test[features])[:, 1]
    lo, hi = bootstrap_auc_ci(y_te, prob)
    rows = [{"model": "Logistic regression (unweighted)", **calibration_stats(y_te, prob),
             "auc_lo": lo, "auc_hi": hi, "train_events": int(y_tr.sum())}]
    if all_models:
        table, _ = transfer(train, test, features=features, target=target)
        rows += table.assign(train_events=int(y_tr.sum())).to_dict("records")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--all-models", action="store_true", help="also tune SVM, random forest and boosting")
    args = ap.parse_args()
    df, status = samples.load_run(RESULTS / "llm_raw" / args.run)
    source = load_nhanes(cycles=NHANES_EXTRA, with_sleep=False)

    rows = []
    for pop in sorted(df["population"].unique()):
        test = real_test(pop)
        train_sets = {}
        n_ref = int(df[(df.population == pop) & (df.attempt == 1)].groupby(["model", "arm", "rep"]).size().median())
        train_sets["NHANES 2005-2016 (real, full)"] = ("real reference", source)
        train_sets[f"NHANES 2005-2016 (real, n={n_ref})"] = ("real reference", source.sample(n_ref, random_state=0))
        for code, (label, cls) in baselines.BASELINES.items():
            train_sets[f"{code} {label}"] = ("baseline", baseline_by_sex(cls, source, n_ref, pop, seed=1))
        for v in (3, 4):
            train_sets[f"Mendeley v{v} (synthetic anchor)"] = ("anchor", load_mendeley(v))
        for model, arm, _, rep, _, final, _ in samples.groups(df[df.population == pop], status):
            ok = final[final.status == "ok"].reset_index(drop=True)
            if arm == "A0":
                ok = with_demographics(ok[ITEMS], pop, seed=rep)
            else:
                ok = ok.assign(**{q: ok[q].astype(int) for q in ITEMS},
                               age=pd.to_numeric(ok["age"], errors="coerce"), female=ok["female"].astype(int))
            train_sets[f"{model} {arm} r{rep}"] = ("llm", ok)

        for task, (features, target) in tasks(pop).items():
            if task.startswith("T1"):
                rows.append({"population": pop, "task": task, "train": "PHQ-2 sum (rule, no training)",
                             "kind": "rule", "auc": phq2_rule(test, target=target)["auc_phq2_sum"]})
            for name, (kind, train) in train_sets.items():
                for r in fit_and_score(train, test, features, target, args.all_models):
                    rows.append({"population": pop, "task": task, "train": name, "kind": kind,
                                 "n_train": len(train), **r})

    out = pd.DataFrame(rows)
    path = RESULTS / f"llm_{args.run}_tstr.csv"
    out.to_csv(path, index=False)
    show = ["task", "train", "n_train", "train_events", "auc", "auc_lo", "auc_hi", "cal_slope",
            "cal_intercept", "expected_observed_ratio", "skipped"]
    lr = out[out["model"].fillna("").str.startswith("Logistic") | (out["kind"] == "rule")]
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.float_format", "{:.3f}".format):
        print(lr[[c for c in show if c in lr]].to_string(index=False))
    print(f"\nSaved {path}")
