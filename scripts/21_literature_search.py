# Systematic literature search: fixed queries in arXiv, OpenAlex and PubMed, deduplicated by DOI/arXiv id/title.
# Usage: 21_literature_search.py [--max 500]
# Outputs: results/literature/hits.csv (one row per record), results/literature/counts.csv (hits per query and source)
import argparse
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date

import pandas as pd
from _common import RESULTS

LLM = ['"large language model"', '"large language models"', 'LLM', 'LLMs', 'GPT', 'ChatGPT', '"generative AI"']
SIM = ['"synthetic respondents"', '"simulated respondents"', '"silicon samples"', '"silicon sampling"',
       '"synthetic participants"', '"simulated participants"', '"synthetic survey"', '"survey simulation"',
       '"simulated patients"', '"synthetic patients"', 'persona', 'personas', '"virtual respondents"',
       '"human simulation"', '"synthetic data"']
DEP = ['"PHQ-9"', '"PHQ-8"', '"Patient Health Questionnaire"', '"GAD-7"', 'depression', 'depressive',
       '"mental health"', 'suicidal', 'suicide', 'psychometric']
SMALL = ['"small sample"', '"small samples"', '"sample size"', '"pilot data"', '"human data"', '"few respondents"',
         '"effective sample size"', 'copula', '"joint distribution"', '"correlation structure"', '"inter-item"']

# Each query is a list of OR-blocks joined by AND; "from" is the first publication year kept.
QUERIES = {
    "Q1_llm_respondents_mental_health": {"blocks": [LLM, SIM, DEP], "from": 2022},
    "Q2_llm_respondents_small_samples": {"blocks": [LLM, SIM[:8] + ['"survey responses"'], SMALL], "from": 2022},
    "Q3_llm_suicide_item": {"blocks": [LLM, ['"suicidal ideation"', '"suicide risk"', '"item 9"', '"self-harm"'],
                                       SIM + ['simulate', 'simulated', 'questionnaire']], "from": 2022},
    "Q4_phq_borrowing": {"blocks": [['"PHQ-9"', '"Patient Health Questionnaire"', '"depressive symptoms"'],
                                    ['copula', '"synthetic data"', '"borrowing strength"', '"informative prior"',
                                     '"transfer learning"', '"anchor items"', '"item parameters"'],
                                    ['population', 'populations', 'countries', 'country', 'cohort', 'cohorts']],
                         "from": 2001},
    "Q5_structure_transfer": {"blocks": [['copula', '"correlation matrix"', '"dependence structure"'],
                                         ['borrow', 'borrowing', 'borrowed', 'transferable', '"transfer learning"',
                                          '"external data"'],
                                         ['survey', 'questionnaire', '"synthetic population"', 'respondents',
                                          'psychometric', '"ordinal data"']], "from": 2001},
    "Q6_phq_network_generalizability": {"blocks": [['"PHQ-9"', '"Patient Health Questionnaire"'],
                                                   ['"network structure"', '"network analysis"', '"inter-item correlations"',
                                                    '"measurement invariance"'],
                                                   ['countries', '"cross-national"', '"cross-country"', '"cross-cultural"',
                                                    'replicability', 'generalizability']], "from": 2001},
    "Q7_llm_survey_respondents": {"blocks": [LLM, ['"silicon sample"', '"silicon samples"', '"silicon sampling"',
                                                   '"synthetic respondent"', '"synthetic respondents"',
                                                   '"simulated respondent"', '"simulated respondents"',
                                                   '"synthetic participants"', '"synthetic social data"',
                                                   '"survey simulation"', '"simulating survey"', '"simulate survey"',
                                                   '"simulate human"', '"simulating human"', '"survey-augmented"'],
                                             ['survey', 'surveys', 'countries', 'population', 'populations',
                                              'questionnaire', '"public opinion"']], "from": 2022},
    "Q8_llm_simulated_patients_scales": {"blocks": [LLM, ['simulated', 'simulating', 'simulate', 'synthetic'],
                                                    ['"PHQ-9"', '"PHQ-8"', '"GAD-7"', '"Patient Health Questionnaire"',
                                                     '"depression scale"', '"psychiatric patients"', '"item response theory"',
                                                     '"measurement invariance"', '"differential item functioning"']],
                                         "from": 2022},
}


def get(url, pause):
    for k in range(5):
        try:
            time.sleep(pause)
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "literature-search/1.0"}),
                                        timeout=90) as r:
                return r.read()
        except Exception as e:
            print(f"  retry {k + 1}: {e}", flush=True)
            wait = getattr(e, "headers", None) and e.headers.get("Retry-After")
            time.sleep(min(int(wait), 120) + 5 if str(wait).isdigit() else 10 * (k + 1))
    raise RuntimeError(url)


def openalex(blocks, start, limit):
    q = " AND ".join("(" + " OR ".join(b) + ")" for b in blocks)
    f = urllib.parse.quote(f"title_and_abstract.search:{q},from_publication_date:{start}-01-01")
    out, page, total = [], 1, 0
    while len(out) < limit:
        d = json.loads(get(f"https://api.openalex.org/works?filter={f}&per-page=100&page={page}&sort=relevance_score:desc", 1))
        total = d["meta"]["count"]
        for w in d["results"]:
            inv = w.get("abstract_inverted_index") or {}
            words = sorted((p, t) for t, ps in inv.items() for p in ps)
            src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name")
            out.append({"title": w["title"], "year": w["publication_year"], "venue": src, "doi": w.get("doi"),
                        "url": w["id"], "abstract": " ".join(t for _, t in words),
                        "authors": "; ".join(a["author"]["display_name"] for a in w["authorships"][:3])})
        if len(d["results"]) < 100:
            break
        page += 1
    return total, out[:limit]


def arxiv(blocks, start, limit):
    q = " AND ".join("(" + " OR ".join(f"{fld}:{t}" for t in b for fld in ("ti", "abs")) + ")" for b in blocks)
    q += f" AND submittedDate:[{start}01010000 TO {date.today():%Y%m%d}2359]"
    ns = {"a": "http://www.w3.org/2005/Atom", "o": "http://a9.com/-/spec/opensearch/1.1/"}
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"search_query": q, "max_results": limit, "sortBy": "relevance"})
    root = ET.fromstring(get(url, 4))
    out = []
    for e in root.findall("a:entry", ns):
        one = lambda t: " ".join((e.findtext(f"a:{t}", "", ns)).split())
        out.append({"title": one("title"), "year": int(one("published")[:4]), "venue": "arXiv", "doi": None,
                    "url": one("id"), "abstract": one("summary"),
                    "authors": "; ".join(a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)[:3])})
    return int(root.findtext("o:totalResults", "0", ns)), out


def pubmed(blocks, start, limit):
    q = " AND ".join("(" + " OR ".join(f"{t}[tiab]" for t in b) + ")" for b in blocks) + f" AND {start}:3000[dp]"
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    d = json.loads(get(base + "esearch.fcgi?" + urllib.parse.urlencode(
        {"db": "pubmed", "term": q, "retmax": limit, "retmode": "json", "sort": "relevance"}), 1))["esearchresult"]
    if not d["idlist"]:
        return int(d["count"]), []
    root = ET.fromstring(get(base + "efetch.fcgi?" + urllib.parse.urlencode(
        {"db": "pubmed", "id": ",".join(d["idlist"]), "retmode": "xml"}), 1))
    out = []
    for a in root.findall("PubmedArticle"):
        text = lambda p: " ".join("".join(x.itertext()) for x in a.findall(p))
        doi = text(".//PubmedData/ArticleIdList/ArticleId[@IdType='doi']")
        year = re.search(r"\d{4}", text(".//JournalIssue/PubDate"))
        out.append({"title": text(".//ArticleTitle"), "year": int(year.group()) if year else None,
                    "venue": text(".//Journal/Title"), "doi": doi or None,
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{a.findtext('.//PMID')}", "abstract": text(".//AbstractText"),
                    "authors": "; ".join(x.text or "" for x in a.findall(".//Author/LastName")[:3])})
    return int(d["count"]), out


def title_key(t):
    return re.sub(r"[^a-z0-9]", "", (t or "").lower())[:90]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=500)
    args = ap.parse_args()
    folder = RESULTS / "literature"
    folder.mkdir(parents=True, exist_ok=True)
    rows, counts = [], []
    for name, q in QUERIES.items():
        for source, fn in (("arxiv", arxiv), ("openalex", openalex), ("pubmed", pubmed)):
            # Finished searches are kept on disk, so a rerun only asks for what is missing.
            cache = folder / f"{name}_{source}.json"
            if cache.exists():
                total, got = json.loads(cache.read_text(encoding="utf-8"))
            else:
                try:
                    total, got = fn(q["blocks"], q["from"], args.max)
                except RuntimeError:
                    print(f"{name} {source}: FAILED, rerun later", flush=True)
                    counts.append({"query": name, "source": source, "found": None, "kept": 0, "date": str(date.today())})
                    continue
                cache.write_text(json.dumps([total, got]), encoding="utf-8")
            print(f"{name} {source}: {total} found, {len(got)} kept", flush=True)
            counts.append({"query": name, "source": source, "found": total, "kept": len(got), "date": str(date.today())})
            rows += [{"query": name, "source": source, **r} for r in got]
    pd.DataFrame(counts).to_csv(folder / "counts.csv", index=False)
    t = pd.DataFrame(rows)
    t["key"] = t.title.map(title_key)
    t = t[t.key != ""].sort_values("abstract", key=lambda a: -a.fillna("").str.len())
    hits = t.groupby("key", sort=False).agg({"title": "first", "year": "min", "venue": "first", "doi": "first", "url": "first",
                                             "authors": "first", "abstract": "first",
                                             "query": lambda x: "; ".join(sorted(set(x))),
                                             "source": lambda x: "; ".join(sorted(set(x)))}).reset_index(drop=True)
    hits.to_csv(folder / "hits.csv", index=False)
    print(f"{len(t)} records, {len(hits)} after removing duplicates")
