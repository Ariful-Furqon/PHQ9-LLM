# Forced-choice generation with transformers: arms A1F, A4F, A6 (LoRA), A7 (KG item by item), A8 (KG fusion).
# Usage: 11_generate_forced.py --run pilot --arms A1F A4F A7 A8 --alphas 0.25 0.5 0.75 --n 100
#        11_generate_forced.py --run pilot --arms A6 --adapter results/lora/qwen7b --n 100
from pathlib import Path

import argparse

import numpy as np
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import RESULTS

from phqaudit.kg import build, retrieve
from phqaudit.llm import forced, providers
from phqaudit.llm import personas as P


def arm_label(arm, alpha):
    return f"A8 a={alpha:g}" if arm == "A8" else arm


def hooks(arm, graph, people, alpha):
    # (context_fn, prior_fn) for one batch of persona dicts.
    if arm == "A4F":
        static = [retrieve.context_for(graph, p, "A4") for p in people]
        return (lambda i, s: static[i]), None
    if arm == "A7":
        return (lambda i, s: retrieve.sequential_facts(graph, people[i], s)), None
    if arm == "A7b":
        return (lambda i, s: retrieve.table_facts(graph, people[i], s)), None
    if arm == "A8":
        return None, (lambda i, s: retrieve.kg_prior(graph, people[i], s))
    return None, None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--arms", nargs="+", required=True, choices=list(forced.FORCED_ARMS))
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.25, 0.5, 0.75], help="LLM weights for A8")
    ap.add_argument("--base", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--populations", nargs="+", default=["NHANES"], choices=P.POPULATIONS)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--persona", default="full", choices=["full", "core"], help="core = same wording for every sample")
    ap.add_argument("--kg", default="kg", help="KG folder under results/ (kg_dev for alpha selection)")
    args = ap.parse_args()
    if ("A6" in args.arms) != bool(args.adapter) or (args.adapter and args.arms != ["A6"]):
        raise SystemExit("A6 runs alone and needs --adapter; the other arms run without one.")

    label = Path(args.base).name + (f"+lora-{Path(args.adapter).name}" if args.adapter else "") + " (forced)"
    cache = RESULTS / "llm_raw" / args.run / f"{providers.safe_name(label)}.jsonl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    done = providers._done_keys(cache)
    graph = build.load(RESULTS / args.kg)
    kg_hash = (RESULTS / args.kg / "phq9_kg.sha").read_text().strip()
    model, tok = forced.load(args.base, args.adapter, args.load_4bit)

    runs = [(arm, a) for arm in args.arms for a in (args.alphas if arm == "A8" else [None])]
    with cache.open("a", encoding="utf-8") as f:
        for pop in args.populations:
            people = P.sample_personas(pop, args.n, seed=0)  # same personas as 07_generate.py
            for arm, alpha in runs:
                name = arm_label(arm, alpha)
                for rep in range(args.reps):
                    key = lambda p: f"{label}|{name}|{pop}|{p['persona_id']}|r{rep}"
                    todo = [p.to_dict() for _, p in people.iterrows() if key(p) not in done]
                    print(f"{label} {name} / {pop} rep {rep}: {len(todo)} personas to run", flush=True)
                    for s in range(0, len(todo), args.batch):
                        chunk = todo[s:s + args.batch]
                        seed = providers.stable_seed(label, name, pop, rep, s)
                        context_fn, prior_fn = hooks(arm, graph, chunk, alpha)
                        scores, probs = forced.respond_batch(
                            model, tok, [P.persona_text(p, args.persona) for p in chunk], np.random.default_rng(seed),
                            args.temperature, context_fn=context_fn, prior_fn=prior_fn,
                            alpha=alpha if alpha is not None else 1.0)
                        opts = {"kg_hash": kg_hash, "persona_style": args.persona, **({"alpha": alpha} if alpha is not None else {})}
                        for p, sc, pr in zip(chunk, scores, probs):
                            f.write(forced.dumps(forced.cache_line(key(p), label, name, pop, p, rep, sc, pr,
                                                                   seed, opts)) + "\n")
                        f.flush()
                    print(f"  done {len(todo)}", flush=True)
    print(f"saved to {cache}")
