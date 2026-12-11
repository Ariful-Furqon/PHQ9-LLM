# PHQ-9 knowledge graph: qualitative layer (literature) + quantitative layer (NHANES 2005-2016, 18-25 y).
import hashlib
import json

import networkx as nx
import numpy as np

from .. import sequential
from ..data import ITEMS, NHANES_EXTRA, load_nhanes
from ..fidelity import polychoric_matrix

ITEM_LABELS = {
    "q1": "little interest or pleasure", "q2": "feeling down or hopeless",
    "q3": "sleep problems", "q4": "tiredness or low energy", "q5": "appetite problems",
    "q6": "feeling bad about oneself", "q7": "trouble concentrating",
    "q8": "slowed or restless movement", "q9": "thoughts of death or self-harm",
}
# DSM-5 major depressive episode criterion A, as mapped by Kroenke et al. (2001)
CRITERIA = {
    "q1": ("A2", "markedly diminished interest or pleasure"),
    "q2": ("A1", "depressed mood"),
    "q3": ("A4", "insomnia or hypersomnia"),
    "q4": ("A6", "fatigue or loss of energy"),
    "q5": ("A3", "change in appetite or weight"),
    "q6": ("A7", "feelings of worthlessness or excessive guilt"),
    "q7": ("A8", "diminished ability to think or concentrate"),
    "q8": ("A5", "psychomotor agitation or retardation"),
    "q9": ("A9", "recurrent thoughts of death or suicidal ideation"),
}
SOMATIC = ("q3", "q4", "q5")  # somatic cluster of two-factor PHQ-9 models
COGNITIVE_AFFECTIVE = ("q1", "q2", "q6", "q7", "q9")
SOURCE = "NHANES 2005-2016, ages 18-25 (United States general population)"
BANDS = ((0, 4, "minimal (0-4)"), (5, 9, "mild (5-9)"), (10, 14, "moderate (10-14)"),
         (15, 27, "moderately severe or severe (15-27)"))
REST_BANDS = ((0, 4), (5, 9), (10, 27))


def _add_qualitative(g):
    g.add_node("concept:core", kind="concept", label="core symptom of depression")
    g.add_node("concept:somatic", kind="concept", label="somatic symptom cluster")
    g.add_node("concept:cogaff", kind="concept", label="cognitive-affective symptom cluster")
    for q in ITEMS:
        code, text = CRITERIA[q]
        g.add_node(f"item:{q}", kind="item", label=ITEM_LABELS[q])
        g.add_node(f"dsm:{code}", kind="criterion", label=text)
        g.add_edge(f"item:{q}", f"dsm:{code}", relation="maps_to", source="kroenke2001")
        cluster = "concept:somatic" if q in SOMATIC else "concept:cogaff" if q in COGNITIVE_AFFECTIVE else None
        if cluster:
            g.add_edge(f"item:{q}", cluster, relation="belongs_to", source="phq9_two_factor")
    for q in ("q1", "q2"):
        g.add_edge(f"item:{q}", "concept:core", relation="is_a", source="dsm5")
    for a in ("q1", "q2"):
        g.add_edge("item:q9", f"item:{a}", relation="rarely_without", source="symptom_network_literature")
    g.add_edge("item:q9", "concept:cogaff", relation="least_endorsed_in", source="general_population_studies")
    for q in ("q3", "q4"):
        g.add_edge(f"item:{q}", "concept:somatic", relation="most_endorsed_in", source="general_population_studies")
    g.add_node("factor:female", kind="factor", label="female sex")
    g.add_node("factor:short_sleep", kind="factor", label="short sleep (under 6 hours)")
    g.add_edge("factor:female", "concept:core", relation="associated_with_more", source="sex_differences_literature")
    for q in ("q3", "q4", "q7"):
        g.add_edge("factor:short_sleep", f"item:{q}", relation="associated_with_more", source="sleep_literature")


def quantitative_stats(source):
    # Statistics of the source sample used as edge and node weights.
    x = source[ITEMS].to_numpy()
    total = x.sum(axis=1)
    stats = {"n": int(len(x)), "source": SOURCE, "prevalence": {}, "prevalence_ge2": {},
             "bands": {}, "polychoric": {}, "q9_conditional": []}
    for sex, mask in (("female", source["female"].to_numpy() == 1), ("male", source["female"].to_numpy() == 0)):
        stats["prevalence"][sex] = {q: float((x[mask, j] >= 1).mean()) for j, q in enumerate(ITEMS)}
        stats["prevalence_ge2"][sex] = {q: float((x[mask, j] >= 2).mean()) for j, q in enumerate(ITEMS)}
        stats["bands"][sex] = {label: float(((total[mask] >= lo) & (total[mask] <= hi)).mean())
                               for lo, hi, label in BANDS}
    r = polychoric_matrix(x)
    for i in range(len(ITEMS)):
        for j in range(i + 1, len(ITEMS)):
            stats["polychoric"][f"{ITEMS[i]}-{ITEMS[j]}"] = float(r[i, j])
    # P(item j | sum of earlier items) by sex, for sequential elicitation (arm A7)
    stats["sequential"] = {sex: sequential.conditional_tables(x[source["female"].to_numpy() == f])
                           for sex, f in (("female", 1), ("male", 0))}
    rest = total - x[:, 8]
    others = (x[:, :8] >= 1).mean(axis=1)  # share of items 1-8 endorsed
    for lo, hi in REST_BANDS:
        m = (rest >= lo) & (rest <= hi)
        stats["q9_conditional"].append({"rest_lo": lo, "rest_hi": hi, "n": int(m.sum()),
                                        "p_q9": float((x[m, 8] >= 1).mean()),
                                        "p_other_items": float(others[m].mean())})
    return stats


def _add_quantitative(g, stats):
    for sex in ("female", "male"):
        for q in ITEMS:
            g.nodes[f"item:{q}"][f"prevalence_{sex}"] = stats["prevalence"][sex][q]
            g.nodes[f"item:{q}"][f"prevalence_ge2_{sex}"] = stats["prevalence_ge2"][sex][q]
    for pair, r in stats["polychoric"].items():
        a, b = pair.split("-")
        g.add_edge(f"item:{a}", f"item:{b}", relation="co_occurs_with", weight=r, source="nhanes_source")
    g.graph["stats"] = stats


def build_graph(source=None):
    if source is None:
        source = load_nhanes(cycles=NHANES_EXTRA, with_sleep=False)
    g = nx.MultiDiGraph(name="PHQ-9 knowledge graph", source=SOURCE)
    _add_qualitative(g)
    _add_quantitative(g, quantitative_stats(source))
    return g


def to_jsonld(g):
    data = nx.node_link_data(g, edges="edges")
    data["@context"] = {"@vocab": "urn:phqkg:", "label": "http://www.w3.org/2000/01/rdf-schema#label"}
    return data


def to_turtle(g):
    from rdflib import Graph, Literal, Namespace, RDFS
    ns = Namespace("urn:phqkg:")
    rg = Graph()
    rg.bind("phq", ns)
    node = lambda n: ns[n.replace(":", "/")]
    for n, attrs in g.nodes(data=True):
        rg.add((node(n), RDFS.label, Literal(attrs.get("label", n))))
        for k, v in attrs.items():
            if k not in ("label",) and isinstance(v, (int, float, str)):
                rg.add((node(n), ns[k], Literal(v)))
    for a, b, attrs in g.edges(data=True):
        rg.add((node(a), ns[attrs["relation"]], node(b)))
    return rg.serialize(format="turtle")


def graph_hash(g):
    blob = json.dumps(to_jsonld(g), sort_keys=True, default=float).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def save(g, directory):
    from pathlib import Path
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    (d / "phq9_kg.jsonld").write_text(json.dumps(to_jsonld(g), indent=1, default=float), encoding="utf-8")
    (d / "phq9_kg.ttl").write_text(to_turtle(g), encoding="utf-8")
    h = graph_hash(g)
    (d / "phq9_kg.sha").write_text(h + "\n", encoding="utf-8")
    return h


def load(directory):
    from pathlib import Path
    data = json.loads((Path(directory) / "phq9_kg.jsonld").read_text(encoding="utf-8"))
    data.pop("@context", None)
    g = nx.node_link_graph(data, edges="edges", directed=True, multigraph=True)
    seq = g.graph.get("stats", {}).get("sequential")
    if seq:  # JSON turned the band keys into strings
        g.graph["stats"]["sequential"] = {sex: [{int(b): tuple(c) for b, c in item.items()} for item in tables]
                                          for sex, tables in seq.items()}
    return g
