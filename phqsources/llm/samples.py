# Raw generation cache -> one parsed row per response, and the final sample per (model, arm, population, rep).
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import parse, providers


def _entropy_bits(dist):
    if not dist:
        return None
    return float(np.mean([-(np.array(d["p"]) * np.log2(np.clip(d["p"], 1e-12, 1))).sum() for d in dist.values()]))


def parse_lines(lines):
    rows, status = [], Counter()
    for line in lines:
        meta = {"model": line["model"], "arm": line["arm"], "population": line["population"], "rep": line["rep"]}
        group = (meta["model"], meta["arm"], meta["population"])
        if line.get("error"):
            status[group + ("error",)] += 1
            continue
        if line["arm"] == "A0":
            got = parse.parse_rows(line["response"])
            status[group + ("rows_requested",)] += line["rows"]
            rows += [{**meta, **s, "status": "ok", "attempt": 1} for s in got]
            continue
        scores, st = parse.parse_items(line["response"])
        if line.get("item_probs"):  # forced-choice arms store P(0..3) directly
            dist = {q: {"p": p, "digit_mass": 1.0} for q, p in line["item_probs"].items()}
        else:
            dist = parse.item_distributions(line.get("logprobs"))
        q9 = dist.get("q9", {})
        p = line["persona"]
        rows.append({**meta, **scores, "status": st, "persona_id": line["persona_id"],
                     "attempt": line.get("attempt", 1), "female": p["female"], "age": p.get("age"),
                     "q9_digit_mass": q9.get("digit_mass"), "q9_p0": q9["p"][0] if q9 else None,
                     "entropy_mean": _entropy_bits(dist)})
    return pd.DataFrame(rows), status


def load_run(raw_dir):
    lines = [l for f in sorted(Path(raw_dir).glob("*.jsonl")) for l in providers.read_cache(f)]
    return parse_lines(lines)


def groups(df, status):
    # Yields (model, arm, population, rep, first, final, n_requested). final keeps one
    # answer per persona: the first attempt if complete, else the retry.
    for (model, arm, pop, rep), g in df.groupby(["model", "arm", "population", "rep"]):
        if arm == "A0":
            yield model, arm, pop, rep, g, g, status[(model, arm, pop, "rows_requested")]
            continue
        first = g[g.attempt == 1]
        final = (g.assign(_bad=g.status != "ok").sort_values(["persona_id", "_bad", "attempt"])
                 .drop_duplicates("persona_id").drop(columns="_bad"))
        yield model, arm, pop, rep, first, final, len(first)
