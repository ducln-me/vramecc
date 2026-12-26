#!/usr/bin/env python3
"""Compare plain and protected generation: speed, and whether the text stays the same.

usage: generate.py <model> <plain|protected> <out.json> <text file> [--batch 8] [--prompt 1024] [--new 384] [--rounds 3]
The prompts are pieces of the text file. Both modes run the same steps with the same kind of cache; "plain" does not
check anything. Compare the "tokens" of two result files to see whether memory faults changed the text.
"""

import argparse
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vramecc import protect  # noqa: E402


@torch.no_grad()
def plain(model, prompt, new):
    cache = StaticCache(config=model.config, max_cache_len=prompt.shape[1] + new)
    tokens, out = prompt.to(model.device), []
    for _ in range(new):
        tokens = model(input_ids=tokens, past_key_values=cache, logits_to_keep=1).logits[:, -1].argmax(-1, keepdim=True)
        out.append(tokens)
    return torch.cat([prompt, torch.cat(out, 1).cpu()], 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("mode", choices=["plain", "protected"])
    p.add_argument("out")
    p.add_argument("text")
    for name, value in (("batch", 8), ("prompt", 1024), ("new", 384), ("rounds", 3)):
        p.add_argument("--" + name, type=int, default=value)
    a = p.parse_args()
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).eval()
    shield = protect(model, "cuda", keep_copy=a.mode == "protected")
    with open(a.text, encoding="utf-8") as f:
        ids = AutoTokenizer.from_pretrained(a.model)(f.read(), return_tensors="pt").input_ids[0]
    starts = torch.linspace(0, len(ids) - a.prompt, a.rounds * a.batch).long().tolist()
    prompts = torch.stack([ids[s:s + a.prompt] for s in starts]).view(a.rounds, a.batch, a.prompt)
    tokens, seconds, events, repeated = [], [], {}, 0
    plain(model, prompts[0][:, :32], 4)  # warm up
    for prompt in prompts:
        torch.cuda.synchronize()
        start = time.perf_counter()
        if a.mode == "plain":
            out = plain(model, prompt, a.new)
        else:
            out = shield.generate(prompt, a.new, eos_token_id=[])
            repeated += shield.last_report.repeated
            for e in shield.last_report.events:
                kind = ("kv" if e.name.startswith("kv.") else "weights") + ("" if e.repaired else ", not repaired")
                events[kind] = events.get(kind, 0) + 1
        seconds.append(time.perf_counter() - start)
        tokens += out[:, a.prompt:].tolist()
    result = dict(mode=a.mode, ms_per_step=[round(1000 * s / a.new, 2) for s in seconds], events=events,
                  repeated=repeated, peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(a.out, result, flush=True)
    with open(a.out, "w") as f:
        json.dump(dict(result, tokens=tokens), f)


if __name__ == "__main__":
    main()
