# Build the PHQ-9 knowledge graph from the NHANES source cycles (2005-2016, ages 18-25).
# --dev builds it from 2005-2014 only (results/kg_dev), for choosing alpha on 2015-2016.
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import RESULTS

from phqsources.data import NHANES_DEV, NHANES_EXTRA
from phqsources.kg import build

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    args = ap.parse_args()
    KG_DIR = RESULTS / ("kg_dev" if args.dev else "kg")
    g = build.build_graph(cycles=NHANES_DEV if args.dev else NHANES_EXTRA)
    h = build.save(g, KG_DIR)
    s = g.graph["stats"]
    print(f"KG saved to {KG_DIR} (hash {h}): {g.number_of_nodes()} nodes, {g.number_of_edges()} edges, "
          f"source n = {s['n']}")
    for sex in ("female", "male"):
        prev = s["prevalence"][sex]
        print(f"  {sex:6s} endorsement q1..q9: " + " ".join(f"{prev[q]:.2f}" for q in prev))
        print(f"  {sex:6s} severity bands: " + json.dumps({k: round(v, 3) for k, v in s["bands"][sex].items()}))
    for row in s["q9_conditional"]:
        print(f"  rest {row['rest_lo']:>2}-{row['rest_hi']:<2} n={row['n']:>5}  P(q9>=1)={row['p_q9']:.3f}  "
              f"P(other item>=1)={row['p_other_items']:.3f}")
