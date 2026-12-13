# Generate PHQ-9 responses via Ollama. Usage: 07_generate.py --run pilot --models <m> --n 100
import argparse
import json
import subprocess
from datetime import datetime, timezone
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import ROOT, RESULTS

from phqaudit.kg import build, rag, retrieve
from phqaudit.llm import personas as P
from phqaudit.llm import parse, prompts, providers

A0_BATCH = 25  # rows requested per call in the naive batch arm
PROMPT_VERSION = "v1"


def build_requests(model, arms, population, n, reps, graph, retriever, options):
    people = P.sample_personas(population, n, seed=0)  # the same personas for every arm and rep
    reqs = []
    for rep in range(reps):
        if "A0" in arms:
            for b in range(-(-n // A0_BATCH)):
                rows = min(A0_BATCH, n - b * A0_BATCH)
                reqs.append({"key": f"{model}|A0|{population}|batch{b:03d}|r{rep}", "model": model,
                             "prompt": prompts.batch_prompt(rows, prompts.POPULATION_DESC[population]),
                             "seed": providers.stable_seed("A0", population, b, rep),
                             # a whole batch needs ~45 tokens per row; the per-respondent cap would cut it
                             "options": {**options, "num_predict": 80 * rows + 200},
                             "meta": {"arm": "A0", "population": population, "batch": b, "rows": rows, "rep": rep}})
        for _, p in people.iterrows():
            p = p.to_dict()
            text = P.persona_text(p)
            for arm in (a for a in arms if a != "A0"):
                if arm == "A2":
                    context = retriever.context_for(text)
                elif arm in ("A3", "A4", "A5"):
                    context = retrieve.context_for(graph, p, arm)
                else:
                    context = None
                reqs.append({"key": f"{model}|{arm}|{population}|{p['persona_id']}|r{rep}", "model": model,
                             "prompt": prompts.respondent_prompt(text, context), "system": prompts.SYSTEM,
                             "seed": providers.stable_seed(arm, p["persona_id"], rep), "options": options,
                             "meta": {"arm": arm, "population": population, "persona_id": p["persona_id"],
                                      "rep": rep, "persona": p}})
    return reqs


def retry_requests(reqs, cache):
    by_key = {line["key"]: line for line in providers.read_cache(cache)}
    out = []
    for r in reqs:
        line = by_key.get(r["key"])
        if r["meta"]["arm"] == "A0" or line is None:
            continue
        if line.get("error") or parse.parse_items(line["response"])[1] != "ok":
            out.append({**r, "key": r["key"] + "|retry1", "seed": providers.stable_seed(r["key"], "retry1"),
                        "meta": {**r["meta"], "attempt": 2}})
    return out


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--arms", nargs="+", default=list(prompts.ARMS))
    ap.add_argument("--populations", nargs="+", default=["NHANES"], choices=P.POPULATIONS)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="cap on generated tokens (leave unset for reasoning models such as gpt-oss)")
    args = ap.parse_args()

    out_dir = RESULTS / "llm_raw" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    kg_dir = RESULTS / "kg"
    if not (kg_dir / "phq9_kg.jsonld").exists():
        raise SystemExit("Knowledge graph not found: run scripts/06_build_kg.py first.")
    graph = build.load(kg_dir)
    retriever = rag.Retriever() if "A2" in args.arms else None
    options = {"temperature": args.temperature}
    if args.max_tokens:
        options["num_predict"] = args.max_tokens

    manifest = {"run": args.run, "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "git_commit": git_commit(), "prompt_version": PROMPT_VERSION,
                "kg_hash": (kg_dir / "phq9_kg.sha").read_text().strip(), "args": vars(args),
                "models": [providers.model_digest(m) for m in args.models]}
    (out_dir / f"manifest_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(manifest, indent=1))

    for model in args.models:
        cache = out_dir / f"{providers.safe_name(model)}.jsonl"
        for pop in args.populations:
            reqs = build_requests(model, args.arms, pop, args.n, args.reps, graph, retriever, options)
            print(f"{model} / {pop}: {len(reqs)} requests", flush=True)
            n_run = providers.run_requests(reqs, cache, workers=args.workers)
            print(f"  ran {n_run} new requests ({len(reqs) - n_run} already cached)", flush=True)
            # Retry invalid answers (incl. refusals) once with a new seed; both attempts kept.
            retries = retry_requests(reqs, cache)
            if retries:
                n_run = providers.run_requests(retries, cache, workers=args.workers)
                print(f"  retried {len(retries)} invalid responses ({n_run} new)", flush=True)
