# Build the PHQ-9 knowledge graph from the NHANES source cycles (2005-2016, ages 18-25).
import json

from _common import RESULTS

from phqaudit.kg import build

KG_DIR = RESULTS / "kg"

if __name__ == "__main__":
    g = build.build_graph()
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
