# Run models through local Ollama; one JSONL line per request, resumable.
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_OPTIONS = {"temperature": 1.0, "num_ctx": 4096}


def safe_name(model):
    # Model label -> file name (llama3.1:8b -> llama3.1_8b).
    out = model.replace(":", "_").replace("/", "_")
    return out.replace(" (", "_").replace(")", "").replace(" ", "_")


def stable_seed(*parts):
    # Deterministic 31-bit seed from any hashable parts.
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


def model_digest(model):
    # Exact build of a local model (digest), so results can be tied to it.
    import ollama
    entry = next((m for m in ollama.list().models if m.model == model), None)
    details = entry.details if entry is not None else None
    return {"model": model, "digest": entry.digest if entry is not None else None,
            "quantization": getattr(details, "quantization_level", None),
            "parameter_size": getattr(details, "parameter_size", None),
            "family": getattr(details, "family", None)}


def _done_keys(path):
    done = set()
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["key"])
                except (json.JSONDecodeError, KeyError):
                    continue  # a line cut off by an interrupted write
    return done


def call(model, prompt, system=None, seed=0, options=None, logprobs=True, top_logprobs=5, retries=3,
         format=None, think=None):
    import ollama
    opts = {**DEFAULT_OPTIONS, **(options or {}), "seed": int(seed)}
    for attempt in range(retries):
        try:
            t0 = time.time()
            r = ollama.generate(model=model, prompt=prompt, system=system, options=opts,
                                logprobs=logprobs, top_logprobs=top_logprobs if logprobs else None, format=format, think=think)
            r = r.model_dump() if hasattr(r, "model_dump") else dict(r)
            return {"response": r.get("response", ""), "thinking": r.get("thinking"),
                    "logprobs": r.get("logprobs"), "eval_count": r.get("eval_count"),
                    "prompt_eval_count": r.get("prompt_eval_count"),
                    "seconds": round(time.time() - t0, 3), "options": opts}
        except Exception as e:  # server busy or model loading; back off and retry
            if attempt == retries - 1:
                return {"response": "", "error": repr(e), "options": opts}
            time.sleep(2 * (attempt + 1))


def run_requests(requests, cache_path, workers=4, keep_logprobs=True, progress_every=50, reduce=None):
    # requests: dicts with key, model, prompt (+ system, seed, options, meta).
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    done = _done_keys(cache_path)
    todo = [r for r in requests if r["key"] not in done]
    lock, n = threading.Lock(), 0

    def work(req):
        out = call(req["model"], req["prompt"], system=req.get("system"),
                   seed=req.get("seed", 0), options=req.get("options"),
                   logprobs=keep_logprobs, format=req.get("format"), think=req.get("think"))
        if reduce:
            out = reduce(req, out)  # e.g. keep one token's logprobs instead of all
        if not keep_logprobs:
            out.pop("logprobs", None)
        return {"key": req["key"], "model": req["model"], **(req.get("meta") or {}),
                "prompt": req["prompt"], "system": req.get("system"), **out,
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool, cache_path.open("a", encoding="utf-8") as f:
        for fut in as_completed(pool.submit(work, r) for r in todo):
            line = fut.result()
            with lock:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
                f.flush()
                n += 1
                if progress_every and n % progress_every == 0:
                    print(f"  {n}/{len(todo)} done ({(time.time() - t0) / n:.2f} s/request)", flush=True)
    return n


def read_cache(cache_path):
    with Path(cache_path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
