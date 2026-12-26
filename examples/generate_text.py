#!/usr/bin/env python3
"""Generate text with a protected model while bits of its KV cache are flipped on purpose.

usage: generate_text.py [model, default Qwen/Qwen2.5-0.5B-Instruct] (needs `pip install transformers`)
"""

import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from vramecc import protect

name = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16).eval()  # stays on the CPU for now
shield = protect(model, "cuda" if torch.cuda.is_available() else "cpu")
prompt = tokenizer("The memory of a graphics card", return_tensors="pt").input_ids
clean = shield.generate(prompt, max_new_tokens=100)

passes = []


def damage(module, args, kwargs):
    passes.append(1)
    if len(passes) in (30, 60):  # pretend the memory failed
        kwargs["past_key_values"].layers[0].values.view(-1).view(torch.int32)[8] ^= 1 << 30


model.register_forward_pre_hook(damage, with_kwargs=True)
repaired = shield.generate(prompt, max_new_tokens=100)
print(tokenizer.decode(repaired[0], skip_special_tokens=True))
print("\nsame text as without faults:", torch.equal(clean, repaired))
for event in shield.last_report.events:
    print("repaired %s at byte %d, bits 0x%x" % (event.name, event.offset, event.xor))
print("tokens generated again:", shield.last_report.repeated)
