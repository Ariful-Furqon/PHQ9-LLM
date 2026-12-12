# KG -> prompt text per persona: A3 qualitative, A4 + quantitative, A5 = A4 with items permuted.
import numpy as np

from ..data import ITEMS
from .build import BANDS, ITEM_LABELS


def derangement(seed=0):
    # Item permutation with no fixed point (every item gets another item's facts).
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(len(ITEMS))
        if not (p == np.arange(len(ITEMS))).any():
            return {ITEMS[i]: ITEMS[p[i]] for i in range(len(ITEMS))}


def _name(q, m):
    q = m[q]
    return f"{q} ({ITEM_LABELS[q]})"


def _names(qs, m):
    return ", ".join(_name(q, m) for q in qs)


def qualitative_facts(g, persona, m):
    facts = []
    for a, b, e in g.edges(data=True):
        if e["relation"] == "maps_to":
            q = a.split(":")[1]
            facts.append(f"{_name(q, m)} | corresponds to DSM-5 criterion | {g.nodes[b]['label']}")
    facts += [
        f"{_names(['q1', 'q2'], m)} | are | the core symptoms of depression",
        f"{_names(['q3', 'q4', 'q5'], m)} | form | a somatic symptom cluster",
        f"{_names(['q1', 'q2', 'q6', 'q7', 'q9'], m)} | form | a cognitive-affective symptom cluster",
        "items in the same cluster | co-occur | more strongly than items in different clusters",
        f"{_name('q9', m)} | is rarely present without | {_name('q1', m)} or {_name('q2', m)}",
        f"{_name('q9', m)} | is | the least frequently endorsed item in general-population samples",
        f"{_names(['q3', 'q4'], m)} | are | the most frequently endorsed items in general-population samples",
    ]
    if persona.get("female"):
        facts.append("women | report | more depressive symptoms than men on average")
    sleep = persona.get("sleep_hours")
    if sleep is not None and sleep < 6:
        facts.append(f"short sleep (under 6 hours) | is associated with more | {_names(['q3', 'q4', 'q7'], m)}")
    return facts


def quantitative_facts(g, persona, m, band_order=None):
    stats = g.graph["stats"]
    sex = "female" if persona.get("female") else "male"
    who = "women" if sex == "female" else "men"
    facts = [f"source | {stats['source']}; figures below are for {who} (n = {stats['n']} respondents in total)"]
    for q in ITEMS:
        p1, p2 = stats["prevalence"][sex][q], stats["prevalence_ge2"][sex][q]
        facts.append(f"{_name(q, m)} | answered 'several days' or more by | {p1:.0%} of {who}; "
                     f"'more than half the days' or more by {p2:.0%}")
    shares = [stats["bands"][sex][label] for _, _, label in BANDS]
    if band_order is not None:
        shares = [shares[i] for i in band_order]
    facts.append("total score (0-27) | distribution among " + who + " | " +
                 ", ".join(f"{label} {s:.0%}" for (_, _, label), s in zip(BANDS, shares)))
    for row in stats["q9_conditional"]:
        facts.append(f"{_name('q9', m)} when items other than it sum to {row['rest_lo']}-{row['rest_hi']} | "
                     f"endorsed by | {row['p_q9']:.0%} (the other items are endorsed by "
                     f"{row['p_other_items']:.0%} on average)")
    pairs = sorted(stats["polychoric"].items(), key=lambda kv: kv[1], reverse=True)
    fmt = lambda kv: f"{m[kv[0].split('-')[0]]}-{m[kv[0].split('-')[1]]} r = {kv[1]:.2f}"
    facts.append("strongest item pairs (polychoric correlation) | " + "; ".join(fmt(kv) for kv in pairs[:5]))
    facts.append("weakest item pairs (polychoric correlation) | " + "; ".join(fmt(kv) for kv in pairs[-3:]))
    return facts


def context_for(g, persona, arm, shuffle_seed=0):
    identity = {q: q for q in ITEMS}
    if arm == "A3":
        facts = qualitative_facts(g, persona, identity)
    elif arm == "A4":
        facts = qualitative_facts(g, persona, identity) + quantitative_facts(g, persona, identity)
    elif arm == "A5":
        m = derangement(shuffle_seed)
        order = list(np.random.default_rng(shuffle_seed).permutation(len(BANDS)))
        facts = qualitative_facts(g, persona, m) + quantitative_facts(g, persona, m, band_order=order)
    else:
        raise ValueError(f"arm {arm} has no knowledge-graph context")
    return "\n".join(f"- {f}" for f in facts)


# ------------------------------------------------------------------ arms A7 and A8: graph used item by item
ANSWER_WORDS = ("not at all", "several days", "more than half the days", "nearly every day")


def _sex(persona):
    return "female" if persona.get("female") else "male"


def _stratum(g, persona):
    from .build import stratum_id
    age = persona.get("age")
    sleep = persona.get("sleep_hours")
    sid = stratum_id(persona.get("female"), int(age) if age is not None else None,
                     round(sleep) if sleep is not None else None)
    return sid if sid in g else None


def kg_prior(g, persona, answers):
    # P(next item = 0..3 | sex, sum of earlier answers): the population-layer table used by A8 and B4.
    from .. import sequential
    j = len(answers)
    _, (p, _) = sequential.lookup(g.graph["stats"]["sequential"][_sex(persona)], j, sum(answers))
    return np.asarray(p, dtype=float)


def sequential_facts(g, persona, answers):
    # Facts retrieved for the next item, given the persona and the answers so far (arm A7).
    from .. import sequential
    j = len(answers)
    q = ITEMS[j]
    node = f"item:{q}"
    who = "women" if persona.get("female") else "men"
    facts = []
    for _, b, e in g.out_edges(node, data=True):
        if e["relation"] == "maps_to":
            facts.append(f"{q} ({ITEM_LABELS[q]}) | corresponds to DSM-5 criterion | {g.nodes[b]['label']}")
        elif e["relation"] == "belongs_to":
            facts.append(f"{q} | belongs to | the {g.nodes[b]['label']}")
    # population layer: the persona's stratum, then the conditional table given earlier answers
    sid = _stratum(g, persona)
    if sid:
        w = next(e["weight"] for _, b, e in g.out_edges(sid, data=True) if b == node)
        facts.append(f"among {g.nodes[sid]['label']} (n = {g.nodes[sid]['n']}) | {q} is answered "
                     f"'several days' or more by | {w:.0%}")
    s = int(sum(answers))
    b, (p, n) = sequential.lookup(g.graph["stats"]["sequential"][_sex(persona)], j, s)
    lo, hi = sequential.BANDS[b]
    if j == 0:
        facts.append(f"{who} | answer {q} | " + ", ".join(f"{w} {v:.0%}" for w, v in zip(ANSWER_WORDS, p)))
    else:
        facts.append(f"{who} whose answers to q1-{ITEMS[j - 1]} sum to {sequential.band_label(lo, hi)} "
                     f"(n = {n}) | answer {q} | " + ", ".join(f"{w} {v:.0%}" for w, v in zip(ANSWER_WORDS, p)))
    # psychometric layer: network neighbours among the items already answered
    nbrs = []
    for a, b, e in g.edges(data=True):
        if e["relation"] == "conditionally_associated_with" and node in (a, b):
            other = (b if a == node else a).split(":")[1]
            if other in ITEMS[:j]:
                nbrs.append((abs(e["weight"]), other, e["weight"]))
    for _, other, w in sorted(nbrs, reverse=True)[:2]:
        facts.append(f"{other} (your answer: {ANSWER_WORDS[answers[ITEMS.index(other)]]}) | is linked to {q} "
                     f"in the symptom network | partial correlation {w:.2f}")
    # qualitative rule edges that point from this item to answered items
    for _, b, e in g.out_edges(node, data=True):
        if e["relation"] == "rarely_without":
            other = b.split(":")[1]
            if other in ITEMS[:j]:
                facts.append(f"{q} | is rarely present without | {other} (your answer: "
                             f"{ANSWER_WORDS[answers[ITEMS.index(other)]]})")
    return "\n".join(f"- {f}" for f in facts)


def table_facts(g, persona, answers):
    # A7b: the same table as kg_prior, as one neutral line (isolates wording effects of A7).
    from .. import sequential
    j = len(answers)
    _, (p, n) = sequential.lookup(g.graph["stats"]["sequential"][_sex(persona)], j, int(sum(answers)))
    who = "women" if persona.get("female") else "men"
    return (f"- among {who} similar to you (n = {n}), answers to {ITEMS[j]} were: "
            + ", ".join(f"{k} = {v:.0%}" for k, v in enumerate(p)))
