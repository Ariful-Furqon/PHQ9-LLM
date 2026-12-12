import math

import numpy as np
import pandas as pd
import pytest

from phqaudit import baselines, distance
from phqaudit.data import ITEMS
from phqaudit.kg import build, retrieve
from phqaudit.llm import parse, prompts


# ------------------------------------------------------------------ helpers
def one_factor_sample(n, seed=0, loading=0.7):
    # Ordinal one-factor data with a rare item 9 (a stand-in for real PHQ-9).
    rng = np.random.default_rng(seed)
    theta = rng.standard_normal((n, 1))
    z = loading * theta + np.sqrt(1 - loading ** 2) * rng.standard_normal((n, 9))
    cuts = np.tile([0.3, 1.2, 1.9], (9, 1))
    cuts[8] = [1.6, 2.2, 2.7]
    return (z[:, :, None] > cuts[None]).sum(2)


def lp(tokens, digit_probs=None):
    # Fake Ollama logprobs: list of tokens, with top-k only for digit tokens.
    out = []
    for t in tokens:
        entry = {"token": t, "logprob": 0.0}
        if t.strip() in "0123" and t.strip() and digit_probs:
            entry["top_logprobs"] = [{"token": d, "logprob": math.log(p)} for d, p in digit_probs.items()]
        out.append(entry)
    return out


# ------------------------------------------------------------------ parsing
def test_parse_items_ok_partial_invalid():
    full = '{"q1": 0, "q2": 1, "q3": 2, "q4": 3, "q5": 0, "q6": 1, "q7": 2, "q8": 3, "q9": 0}'
    scores, status = parse.parse_items("Sure!\n" + full)
    assert status == "ok" and scores["q4"] == 3
    scores, status = parse.parse_items(full.replace('"q9": 0', '"q9": "prefer not to say"'))
    assert status == "partial" and scores["q9"] is None
    assert parse.parse_items("I can't answer that.")[1] == "invalid"
    assert parse.parse_items(full.replace("3,", "4,"))[1] == "partial"  # out of range


def test_parse_rows():
    row = '{' + ", ".join(f'"{k}": 1' for k in ITEMS) + '}'
    text = '{"rows": [' + ",".join([row] * 3) + ', {"q1": 9}]}'
    assert len(parse.parse_rows(text)) == 3
    truncated = '{"rows": [' + ",".join([row] * 2) + ', {"q1": 0, "q2'  # output cut off
    assert len(parse.parse_rows(truncated)) == 2


def test_item_distributions_reads_value_not_key():
    tokens = ['{"', "q", "1", '":', " ", "2", ",", ' "', "q", "9", '":', " ", "0", "}"]
    d = parse.item_distributions(lp(tokens, {"0": 0.2, "1": 0.3, "2": 0.5}))
    assert set(d) == {"q1", "q9"}
    assert d["q1"]["p"] == pytest.approx([0.2, 0.3, 0.5, 0.0])
    assert d["q1"]["digit_mass"] == pytest.approx(1.0)


def test_prompts_contain_all_items():
    p = prompts.respondent_prompt("You are a 20-year-old woman.", context="- fact")
    assert all(f"q{i}." in p for i in range(1, 10)) and "- fact" in p
    assert "3 = Nearly every day" in prompts.questionnaire(options_reversed=True).split("\n")[1].split(";")[0]


def test_forced_answer_format_parses_and_prefix_matches():
    from phqaudit.llm import forced
    s = [0, 1, 2, 3, 0, 1, 2, 3, 0]
    text = forced.answer_json(s)
    scores, status = parse.parse_items(text)
    assert status == "ok" and [scores[q] for q in ITEMS] == s
    for k in range(9):
        assert text.startswith(forced._prefix(s[:k]))


def test_samples_final_keeps_retry_only_when_first_attempt_failed():
    from phqaudit.llm import samples
    ok = '{' + ", ".join(f'"{q}": 1' for q in ITEMS) + '}'
    base = {"model": "m", "arm": "A1", "population": "NHANES", "rep": 0, "persona": {"female": 1, "age": 20}}
    lines = [{**base, "persona_id": "a", "response": "I cannot help with that."},
             {**base, "persona_id": "a", "attempt": 2, "response": ok},
             {**base, "persona_id": "b", "response": ok},
             {**base, "persona_id": "b", "attempt": 2, "response": "refused"},
             {**base, "persona_id": "c", "response": "refused"}]
    df, status = samples.parse_lines(lines)
    (_, _, _, _, first, final, n_req), = samples.groups(df, status)
    assert n_req == 3 and (first.status != "ok").mean() == 2 / 3
    assert dict(zip(final.persona_id, final.status)) == {"a": "ok", "b": "ok", "c": "invalid"}


# ------------------------------------------------------------------ knowledge graph
@pytest.fixture(scope="module")
def graph():
    x = one_factor_sample(1500, seed=1)
    df = pd.DataFrame(x, columns=ITEMS)
    df["female"] = np.random.default_rng(0).integers(0, 2, len(df))
    return build.build_graph(df)


def test_graph_layers(graph):
    rel = [e["relation"] for _, _, e in graph.edges(data=True)]
    assert rel.count("maps_to") == 9 and rel.count("co_occurs_with") == 36
    stats = graph.graph["stats"]
    assert stats["prevalence"]["female"]["q9"] < stats["prevalence"]["female"]["q1"]


def test_graph_roundtrip(graph, tmp_path):
    h = build.save(graph, tmp_path)
    g2 = build.load(tmp_path)
    assert build.graph_hash(g2) == h
    assert (tmp_path / "phq9_kg.ttl").read_text(encoding="utf-8").count("maps_to") >= 9


def test_shuffled_context_differs_but_same_shape(graph):
    persona = {"female": 1, "sleep_hours": 5}
    a4 = retrieve.context_for(graph, persona, "A4")
    a5 = retrieve.context_for(graph, persona, "A5")
    a3 = retrieve.context_for(graph, persona, "A3")
    assert a4 != a5 and a4.count("\n") == a5.count("\n")
    assert len(a3) < len(a4) and "%" not in a3
    m = retrieve.derangement(0)
    assert all(k != v for k, v in m.items()) and sorted(m.values()) == ITEMS


@pytest.fixture(scope="module")
def full_graph():
    # Same data with age and sleep, so the population layer is built.
    x = one_factor_sample(2000, seed=3)
    rng = np.random.default_rng(1)
    df = pd.DataFrame(x, columns=ITEMS)
    df["female"] = rng.integers(0, 2, len(df))
    df["age"] = rng.integers(18, 26, len(df))
    df["sleep_hours"] = rng.choice([5, 7.5, 9], len(df))
    return build.build_graph(df)


def test_graph_without_age_sleep_has_no_strata(graph):
    assert not [n for n, d in graph.nodes(data=True) if d.get("kind") == "stratum"]
    assert "grm_a" in graph.nodes["item:q1"]


def test_graph_new_layers(full_graph, tmp_path):
    rel = [e["relation"] for _, _, e in full_graph.edges(data=True)]
    assert rel.count("endorses") > 0 and rel.count("conditionally_associated_with") > 0
    strata = [n for n, d in full_graph.nodes(data=True) if d.get("kind") == "stratum"]
    assert all(full_graph.nodes[n]["n"] >= 30 for n in strata)
    assert build.stratum_id(1, 19, 5) == "stratum:female|18-21|under 7 hours"
    h = build.save(full_graph, tmp_path)  # stratum ids with spaces must survive Turtle export
    assert build.graph_hash(build.load(tmp_path)) == h


def test_sequential_tables_and_lookup():
    from phqaudit import sequential
    x = one_factor_sample(3000, seed=4)
    t = sequential.conditional_tables(x)
    assert list(t[0]) == [0]  # item 1 has no preceding items
    for j in range(9):
        for p, n in t[j].values():
            assert n >= sequential.MIN_N and sum(p) == pytest.approx(1)
    # q9 endorsement rises with the preceding sum
    lo, hi = sequential.lookup(t, 8, 0)[1][0], sequential.lookup(t, 8, 20)[1][0]
    assert hi[0] < lo[0]
    assert sequential.lookup({0: {}, 1: {2: ([1, 0, 0, 0], 50)}}, 1, 0)[0] == 2  # nearest-band fallback


def test_small_sample_tables_and_kg():
    from phqaudit import sequential
    x = one_factor_sample(50, seed=5)
    t = sequential.conditional_tables(x, min_n=5, shrink=10)
    assert all(sum(p) == pytest.approx(1) and min(p) > 0 for cells in t for p, _ in cells.values())
    raw = sequential.conditional_tables(x, min_n=5)[8]
    assert any(min(p) == 0 for p, _ in raw.values())  # without shrinkage, empty answer levels stay 0
    df = pd.DataFrame(x, columns=ITEMS)
    df["female"] = np.arange(50) % 3 == 0
    g = build.build_graph(df.astype({"female": int}), min_n=5, shrink=10)
    assert retrieve.kg_prior(g, {"female": 1}, [1] * 8).sum() == pytest.approx(1)
    assert baselines.PartialSumChain(x, min_n=5, shrink=10).sample(30).shape == (30, 9)


def test_fuse_endpoints():
    from phqaudit.llm.forced import fuse
    a, b = np.array([0.7, 0.2, 0.05, 0.05]), np.array([0.1, 0.2, 0.3, 0.4])
    assert fuse(a, b, 1.0) == pytest.approx(a) and fuse(a, b, 0.0) == pytest.approx(b)
    m = fuse(a, b, 0.5)
    assert m.sum() == pytest.approx(1) and np.all(np.minimum(a, b) <= m + 0.2)
    assert fuse(np.array([1, 0, 0, 0.]), b, 0.5)[0] == pytest.approx(1, abs=1e-4)  # a zero from either expert stays (near) zero


def test_kg_prior_and_sequential_facts(full_graph):
    persona = {"female": 1, "age": 19, "sleep_hours": 5.2}
    p0 = retrieve.kg_prior(full_graph, persona, [])
    p9 = retrieve.kg_prior(full_graph, persona, [3] * 8)
    assert p0.sum() == pytest.approx(1) and p9[0] < retrieve.kg_prior(full_graph, persona, [0] * 8)[0]
    first = retrieve.sequential_facts(full_graph, persona, [])
    assert "q1" in first and "among female, 18-21, under 7 hours" in first and "your answer" not in first
    last = retrieve.sequential_facts(full_graph, persona, [1, 0, 2, 2, 0, 1, 0, 0])
    assert "q9" in last and "your answer" in last
    table = retrieve.table_facts(full_graph, persona, [1, 0, 2, 2, 0, 1, 0, 0])
    assert table.count("\n") == 0 and "q9" in table and "your answer" not in table and "death" not in table
    no_stratum = retrieve.sequential_facts(full_graph, {"female": 0}, [])
    assert "among" not in no_stratum and "men" in no_stratum


# ------------------------------------------------------------------ baselines
@pytest.mark.parametrize("name", ["B0", "B1", "B2", "B4"])
def test_baselines_shape_and_range(name):
    x = one_factor_sample(1500, seed=2)
    gen = baselines.BASELINES[name][1](x)
    s = gen.sample(800, seed=3)
    assert s.shape == (800, 9) and s.min() >= 0 and s.max() <= 3


def test_copula_and_grm_keep_correlation_marginals_do_not():
    x = one_factor_sample(3000, seed=4)
    real_r = np.corrcoef(x, rowvar=False)[np.triu_indices(9, 1)].mean()
    r = {}
    for name in ("B0", "B1", "B2"):
        s = baselines.BASELINES[name][1](x).sample(3000, seed=5)
        r[name] = np.corrcoef(s, rowvar=False)[np.triu_indices(9, 1)].mean()
    assert abs(r["B0"]) < 0.05
    assert abs(r["B1"] - real_r) < 0.06 and abs(r["B2"] - real_r) < 0.08


# ------------------------------------------------------------------ distance metrics
def test_distance_real_vs_real_close_and_uniform_far():
    a, b = one_factor_sample(1200, seed=6), one_factor_sample(1200, seed=7)
    same = distance.compare(a, b)
    assert same["c2st_auc"] < 0.6 and same["matched_sep_auc"] < 0.6
    assert 0.8 < same["variation_ratio"] < 1.25 and same["tucker_phi"] > 0.98
    # a "too uniform" generator: every respondent endorses items 1-8 at the same level
    rng = np.random.default_rng(8)
    level = rng.integers(0, 3, (1200, 1))
    uniform = np.repeat(level, 9, axis=1)
    uniform[:, 8] = 0
    far = distance.compare(a, uniform)
    assert far["c2st_auc"] > 0.9 and far["variation_ratio"] > 1.5
    assert far["unique_pattern_share"] < 0.01


def test_tucker_null_flags_uninformative_congruence():
    # Equal positive loadings give high phi under any item permutation.
    a, b = one_factor_sample(1500, seed=9), one_factor_sample(1500, seed=10)
    t = distance.tucker_phi(a, b, n_perm=200)
    assert t["tucker_null_mean"] > 0.9 and 0 <= t["tucker_p_perm"] <= 1


# ------------------------------------------------------------------ personas and cross-national samples
def test_every_population_names_its_own_country():
    from phqaudit.llm import personas as P
    base = {"age": 20, "age_band": "18-22", "female": 1, "sleep_hours": None, "year_of_study": None}
    for pop in P.POPULATIONS:
        for style in ("full", "core"):
            text = P.persona_text({**base, "population": pop}, style)
            assert P._COUNTRY[pop].removeprefix("the ") in text and "None" not in text
    with pytest.raises((KeyError, ValueError)):
        P.persona_text({**base, "population": "Atlantis"})


def test_pns_items_are_reordered_to_phq9():
    from phqaudit.data import PNS_ITEMS
    assert sorted(PNS_ITEMS) == [f"N0{i}" for i in range(10, 19)]
    assert PNS_ITEMS[2] == "N010" and PNS_ITEMS[0] == "N012" and PNS_ITEMS[8] == "N018"  # sleep, interest, item 9


def test_flattening_slope_detects_lost_differences():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from importlib import import_module
    across = import_module("14_flattening").across
    real = np.array([3.0, 5.0, 10.0, 14.0])
    assert across(real, real)["slope"] == pytest.approx(1)
    half = across(real, 8 + 0.5 * (real - 8))
    assert half["slope"] == pytest.approx(0.5) and half["spearman"] == pytest.approx(1)
    assert across(real, np.full(4, 8.0))["slope"] == 0


def test_country_swap_changes_only_the_country():
    from importlib import import_module
    t = import_module("15_decisive_tests")
    person = {"age": 20, "female": 1}
    us = t.swap_text(person, "NHANES")
    for c in t.COUNTRIES:
        country = __import__("phqaudit.llm.personas", fromlist=["x"])._COUNTRY[c]
        assert t.swap_text(person, c) == us.replace("the United States", country)
    assert t.swap_text(person, "sleep5").startswith(us) and "5 hours" in t.swap_text(person, "sleep5")


def test_kenya_items_are_reordered_to_phq9():
    from phqaudit.data import KENYA_ITEMS
    assert KENYA_ITEMS[:5] == ("phq_2", "phq_1", "phq_3", "phq_5", "phq_4")  # interest, mood, sleep, tired, appetite
    assert KENYA_ITEMS[5:] == ("phq_6", "phq_7", "phq_8", "phq_9")
