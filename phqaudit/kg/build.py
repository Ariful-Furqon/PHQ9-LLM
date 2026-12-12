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
# Ontology layer. DOID checked in EBI OLS (2026-12-11). LOINC item codes follow the member order
# of the HL7 US Core PHQ-9 panel example (44249-1); only 44250-9 = q1 was confirmed by name.
DOID = {"major depressive disorder": "DOID:1470", "depressive disorder": "DOID:1596"}
LOINC_PANEL, LOINC_TOTAL = "44249-1", "44261-6"
LOINC_ITEMS = {"q1": "44250-9", "q2": "44255-8", "q3": "44259-0", "q4": "44254-1", "q5": "44251-7",
               "q6": "44258-2", "q7": "44252-5", "q8": "44253-3", "q9": "44260-8"}
LOINC_VERIFIED = {"q1"}
LOINC_ANSWERS = {0: ("LA6568-5", "Not at all"), 1: ("LA6569-3", "Several days"),
                 2: ("LA6570-1", "More than half the days"), 3: ("LA6571-9", "Nearly every day")}
AGE_GROUPS = ((18, 21), (22, 25))
SLEEP_GROUPS = ((0, 6, "under 7 hours"), (7, 8, "7-8 hours"), (9, 24, "9 hours or more"))
PCOR_MIN = 0.10  # partial correlations below this are not added as network edges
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


def quantitative_stats(source, min_n=sequential.MIN_N, shrink=0.0):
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
    try:
        r = polychoric_matrix(x)
    except (np.linalg.LinAlgError, ValueError):  # degenerate small sample (e.g. a constant item)
        r = None
    for i in range(len(ITEMS) if r is not None else 0):
        for j in range(i + 1, len(ITEMS)):
            stats["polychoric"][f"{ITEMS[i]}-{ITEMS[j]}"] = float(r[i, j])
    # P(item j | sum of earlier items) by sex, for sequential elicitation (arm A7)
    stats["sequential"] = {sex: sequential.conditional_tables(x[source["female"].to_numpy() == f], min_n, shrink)
                           for sex, f in (("female", 1), ("male", 0))}
    stats["sequential_settings"] = {"min_n": min_n, "shrink": shrink}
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


def _add_ontology(g):
    g.add_node(DOID["major depressive disorder"], kind="disorder", label="major depressive disorder", layer="ontology")
    g.add_node(DOID["depressive disorder"], kind="disorder", label="depressive disorder", layer="ontology")
    g.add_edge(DOID["major depressive disorder"], DOID["depressive disorder"], relation="is_a",
               source="doid", layer="ontology")
    g.add_node(f"loinc:{LOINC_PANEL}", kind="instrument", label="PHQ-9 quick depression assessment panel",
               layer="ontology")
    g.add_node(f"loinc:{LOINC_TOTAL}", kind="score", label="PHQ-9 total score", layer="ontology")
    g.add_edge(f"loinc:{LOINC_PANEL}", f"loinc:{LOINC_TOTAL}", relation="has_member", source="loinc", layer="ontology")
    g.add_edge(f"loinc:{LOINC_PANEL}", DOID["major depressive disorder"], relation="screens_for",
               source="kroenke2001", layer="ontology")
    for v, (code, text) in LOINC_ANSWERS.items():
        g.add_node(f"loinc:{code}", kind="answer", label=text, score=v, layer="ontology")
    for q in ITEMS:
        g.nodes[f"item:{q}"].update(loinc=LOINC_ITEMS[q], loinc_verified=q in LOINC_VERIFIED)
        g.add_edge(f"loinc:{LOINC_PANEL}", f"item:{q}", relation="has_member", source="hl7_us_core", layer="ontology")
        code = CRITERIA[q][0]
        g.add_edge(f"dsm:{code}", DOID["major depressive disorder"], relation="criterion_of",
                   source="dsm5", layer="ontology")


def _add_psychometric(g, source):
    from ..baselines import GradedResponseModel
    x = source[ITEMS].to_numpy()
    try:
        grm = GradedResponseModel(x)
        prec = np.linalg.inv(polychoric_matrix(x))
    except (np.linalg.LinAlgError, ValueError):  # degenerate small sample: skip this layer
        return
    for j, q in enumerate(ITEMS):  # item parameters: discrimination a, thresholds b1..b3
        g.nodes[f"item:{q}"].update(grm_a=float(grm.a[j]), grm_b=[float(b) for b in grm.b[j]])
    d = np.sqrt(np.diag(prec))
    pcor = -prec / np.outer(d, d)  # partial correlation given all other items (symptom network)
    for i in range(len(ITEMS)):
        for j in range(i + 1, len(ITEMS)):
            if abs(pcor[i, j]) >= PCOR_MIN:
                g.add_edge(f"item:{ITEMS[i]}", f"item:{ITEMS[j]}", relation="conditionally_associated_with",
                           weight=float(pcor[i, j]), source="nhanes_source", n=int(len(x)), layer="psychometric")


def stratum_id(female, age, sleep):
    sex = "female" if female else "male"
    a = next((f"{lo}-{hi}" for lo, hi in AGE_GROUPS if lo <= age <= hi), None) if age is not None else None
    s = next((lab for lo, hi, lab in SLEEP_GROUPS if lo <= sleep <= hi), None) if sleep is not None else None
    return "|".join(p for p in (f"stratum:{sex}", a, s) if p)


def _add_population(g, source):
    # Strata of sex x age group x sleep; each holds item endorsement rates and its n.
    if not {"age", "sleep_hours"} <= set(source.columns):
        return
    src = source.dropna(subset=["sleep_hours"])
    x = src[ITEMS].to_numpy()
    ids = [stratum_id(f, a, round(s)) for f, a, s in zip(src["female"], src["age"], src["sleep_hours"])]
    for sid in sorted(set(ids)):
        m = np.array([i == sid for i in ids])
        if m.sum() < sequential.MIN_N:
            continue
        g.add_node(sid, kind="stratum", label=sid.removeprefix("stratum:").replace("|", ", "), n=int(m.sum()),
                   total_mean=float(x[m].sum(1).mean()), phq_ge10=float((x[m].sum(1) >= 10).mean()),
                   layer="population")
        for j, q in enumerate(ITEMS):
            g.add_edge(sid, f"item:{q}", relation="endorses", weight=float((x[m, j] >= 1).mean()),
                       source="nhanes_source", n=int(m.sum()), layer="population")


def build_graph(source=None, cycles=NHANES_EXTRA, min_n=sequential.MIN_N, shrink=0.0):
    if source is None:
        source = load_nhanes(cycles=cycles, with_sleep=True)
    g = nx.MultiDiGraph(name="PHQ-9 knowledge graph", source=SOURCE)
    _add_qualitative(g)
    _add_quantitative(g, quantitative_stats(source, min_n, shrink))
    _add_ontology(g)
    _add_psychometric(g, source)
    _add_population(g, source)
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
    from urllib.parse import quote
    node = lambda n: ns[quote(n.replace(":", "/"), safe="/-.")]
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
