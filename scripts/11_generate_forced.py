# Forced-choice generation with transformers: A1F (base model) or A6 (base + LoRA adapter).
# Usage: 11_generate_forced.py --run pilot --arm A6 --adapter results/lora/qwen7b --n 100
import argparse
import json
from pathlib import Path

import numpy as np
from _common import RESULTS

from phqaudit.llm import forced, providers
from phqaudit.llm import personas as P

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--arm", required=True, choices=list(forced.FORCED_ARMS))
    ap.add_argument("--base", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--populations", nargs="+", default=["NHANES"], choices=P.POPULATIONS)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--load-4bit", action="store_true")
    args = ap.parse_args()
    if (args.arm == "A6") != bool(args.adapter):
        raise SystemExit("A6 needs --adapter; A1F must run without one.")

    label = Path(args.base).name + (f"+lora-{Path(args.adapter).name}" if args.adapter else "") + " (forced)"
    cache = RESULTS / "llm_raw" / args.run / f"{providers.safe_name(label)}.jsonl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    done = providers._done_keys(cache)
    model, tok = forced.load(args.base, args.adapter, args.load_4bit)

    with cache.open("a", encoding="utf-8") as f:
        for pop in args.populations:
            people = P.sample_personas(pop, args.n, seed=0)  # same personas as 07_generate.py
            for rep in range(args.reps):
                todo = [p.to_dict() for _, p in people.iterrows()
                        if f"{label}|{args.arm}|{pop}|{p['persona_id']}|r{rep}" not in done]
                print(f"{label} {args.arm} / {pop} rep {rep}: {len(todo)} personas to run", flush=True)
                for s in range(0, len(todo), args.batch):
                    chunk = todo[s:s + args.batch]
                    seed = providers.stable_seed(label, args.arm, pop, rep, s)
                    scores, probs = forced.respond_batch(model, tok, [P.persona_text(p) for p in chunk],
                                                         np.random.default_rng(seed), args.temperature)
                    for p, sc, pr in zip(chunk, scores, probs):
                        key = f"{label}|{args.arm}|{pop}|{p['persona_id']}|r{rep}"
                        f.write(forced.dumps(forced.cache_line(key, label, args.arm, pop, p, rep, sc, pr, seed)) + "\n")
                    f.flush()
                    print(f"  {min(s + args.batch, len(todo))}/{len(todo)}", flush=True)
    print(f"saved to {cache}")
