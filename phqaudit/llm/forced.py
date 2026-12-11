# Forced-choice answers with transformers: at each item the next token is restricted to "0".."3".
import json

import numpy as np

from ..data import ITEMS
from .prompts import SYSTEM, respondent_prompt

DIGITS = ("0", "1", "2", "3")
FORCED_ARMS = {"A1F": "persona, forced choice (base model)", "A6": "persona, forced choice (LoRA)"}


def answer_json(scores):
    # The exact assistant text used for training and decoding: {"q1": 0, ..., "q9": 2}
    return "{" + ", ".join(f'"{q}": {int(s)}' for q, s in zip(ITEMS, scores)) + "}"


def _prefix(scores):
    # Assistant text up to the value of the next item.
    done = [f'"{q}": {int(s)}' for q, s in zip(ITEMS, scores)]
    return "{" + ", ".join(done + [f'"{ITEMS[len(scores)]}": '])


def chat_text(tok, persona_text, assistant=""):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": respondent_prompt(persona_text)}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + assistant


def digit_ids(tok):
    ids = [tok.encode(d, add_special_tokens=False) for d in DIGITS]
    if any(len(i) != 1 for i in ids):
        raise ValueError("tokenizer does not encode each digit as one token")
    return [i[0] for i in ids]


def check_tokenization(tok):
    # Decoding encodes each prefix on its own; training encodes the full answer. They must agree.
    full = tok.encode(chat_text(tok, "x", answer_json([1] * 9)), add_special_tokens=False)
    part = tok.encode(chat_text(tok, "x", _prefix([1] * 4)), add_special_tokens=False)
    if full[:len(part)] != part:
        raise ValueError("prefix tokenization differs from full-answer tokenization")


def load(base, adapter=None, load_4bit=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {"dtype": torch.bfloat16, "device_map": "cuda", "use_kernels": False}
    if load_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(base, **kw)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    check_tokenization(tok)
    return model, tok


def respond_batch(model, tok, persona_texts, rng, temperature=1.0):
    # Answers q1..q9 in order for a batch of personas; returns (scores, probs) per persona,
    # probs[q] = P("0".."3") at that item given the earlier answers.
    import torch
    ids = digit_ids(tok)
    scores = [[] for _ in persona_texts]
    probs = [{} for _ in persona_texts]
    for j, q in enumerate(ITEMS):
        texts = [chat_text(tok, p, _prefix(s)) for p, s in zip(persona_texts, scores)]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :].float()
        logp = torch.log_softmax(logits[:, ids], dim=-1).cpu().numpy()
        for i in range(len(persona_texts)):
            p = np.exp(logp[i])
            p_t = np.exp(logp[i] / temperature)
            p_t /= p_t.sum()
            scores[i].append(int(rng.choice(4, p=p_t)))
            probs[i][q] = [float(v) for v in p]
    return scores, probs


def cache_line(key, model_label, arm, population, persona, rep, scores, probs, seed):
    return {"key": key, "model": model_label, "arm": arm, "population": population,
            "persona_id": persona["persona_id"], "rep": rep, "persona": persona,
            "response": answer_json(scores), "item_probs": probs, "seed": seed,
            "options": {"decoding": "forced choice over 0-3"}}


def dumps(line):
    return json.dumps(line, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
