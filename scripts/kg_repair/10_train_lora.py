# Fine-tune a LoRA adapter on NHANES 2005-2016 (persona -> PHQ-9 answers). Usage: 10_train_lora.py --name qwen7b
import argparse
import hashlib
import json
import math
import time

import numpy as np
import pandas as pd
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import RESULTS

from phqsources.data import ITEMS, NHANES_EXTRA, load_nhanes
from phqsources.llm import forced
from phqsources.llm.personas import persona_text


def training_examples(source):
    rows = []
    for i, r in source.reset_index(drop=True).iterrows():
        sleep = None if pd.isna(r["sleep_hours"]) else round(r["sleep_hours"])
        p = {"population": "NHANES", "age": int(r["age"]), "female": int(r["female"]), "sleep_hours": sleep}
        rows.append({"persona": persona_text(p), "answer": forced.answer_json(r[ITEMS].astype(int))})
    return rows


def encode(tok, ex, max_len):
    prompt = forced.chat_text(tok, ex["persona"])
    p_ids = tok.encode(prompt, add_special_tokens=False)
    full = tok.encode(prompt + ex["answer"] + tok.eos_token, add_special_tokens=False)[:max_len]
    labels = [-100] * len(p_ids) + full[len(p_ids):]  # loss on the answer only
    return full, labels[:len(full)]


def batches(encoded, size, rng=None):
    order = rng.permutation(len(encoded)) if rng is not None else np.arange(len(encoded))
    for s in range(0, len(order), size):
        chunk = [encoded[i] for i in order[s:s + size]]
        n = max(len(ids) for ids, _ in chunk)
        ids = torch.full((len(chunk), n), 0, dtype=torch.long)
        lab = torch.full((len(chunk), n), -100, dtype=torch.long)
        att = torch.zeros((len(chunk), n), dtype=torch.long)
        for k, (a, b) in enumerate(chunk):  # right padding for training
            ids[k, :len(a)], lab[k, :len(b)], att[k, :len(a)] = torch.tensor(a), torch.tensor(b), 1
        yield ids, lab, att


def mean_loss(model, encoded, size):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for ids, lab, att in batches(encoded, size):
            out = model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=lab.cuda())
            k = (lab[:, 1:] != -100).sum().item()
            tot, n = tot + out.loss.item() * k, n + k
    model.train()
    return tot / n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--base", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--load-4bit", action="store_true", help="QLoRA, if bf16 weights do not fit")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    source = load_nhanes(cycles=NHANES_EXTRA, with_sleep=True)
    examples = training_examples(source)
    val_idx = set(rng.choice(len(examples), len(examples) // 10, replace=False).tolist())
    train_ex = [e for i, e in enumerate(examples) if i not in val_idx]
    val_ex = [e for i, e in enumerate(examples) if i in val_idx]

    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    forced.check_tokenization(tok)
    kw = {"dtype": torch.bfloat16, "device_map": "cuda", "use_kernels": False}
    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(args.base, **kw)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    train_enc = [encode(tok, e, args.max_len) for e in train_ex]
    val_enc = [encode(tok, e, args.max_len) for e in val_ex]
    steps = args.epochs * math.ceil(len(train_enc) / (args.micro_batch * args.accum))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.03 * steps)), steps)

    out_dir = RESULTS / "lora" / args.name
    log = {"args": vars(args), "n_train": len(train_enc), "n_val": len(val_enc),
           "data_sha": hashlib.sha256("".join(e["persona"] + e["answer"] for e in examples).encode()).hexdigest()[:12],
           "val_loss": [mean_loss(model, val_enc, args.micro_batch * 2)]}
    print(f"train {len(train_enc)}, val {len(val_enc)}, {steps} optimizer steps; val loss before: {log['val_loss'][0]:.4f}")

    model.train()
    t0, step = time.time(), 0
    for epoch in range(args.epochs):
        for k, (ids, lab, att) in enumerate(batches(train_enc, args.micro_batch, rng)):
            loss = model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=lab.cuda()).loss / args.accum
            loss.backward()
            if (k + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(), sched.step(), opt.zero_grad()
                step += 1
                if step % 50 == 0:
                    print(f"  epoch {epoch + 1} step {step}/{steps} loss {loss.item() * args.accum:.4f} "
                          f"({(time.time() - t0) / step:.2f} s/step)", flush=True)
        log["val_loss"].append(mean_loss(model, val_enc, args.micro_batch * 2))
        print(f"epoch {epoch + 1}: val loss {log['val_loss'][-1]:.4f}", flush=True)
        model.save_pretrained(out_dir / f"epoch{epoch + 1}")  # keep a usable adapter if the run is cut off

    model.save_pretrained(out_dir)
    log["minutes"] = round((time.time() - t0) / 60, 1)
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=1))
    print(f"adapter saved to {out_dir}")
