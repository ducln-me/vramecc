#!/usr/bin/env python3
"""Protect a model, damage one bit on purpose and watch it being repaired."""

import torch

from vramecc import protect

device = "cuda" if torch.cuda.is_available() else "cpu"
model = torch.nn.Sequential(torch.nn.Linear(512, 512), torch.nn.ReLU(), torch.nn.Linear(512, 10)).eval()
shield = protect(model, device)  # call it while the model is still on the CPU
x = torch.randn(1, 512, device=device)

with torch.no_grad():
    clean = model(x)
    model[0].weight.view(-1).view(torch.int32)[1000] ^= 1 << 30  # pretend the memory failed
    broken = model(x)
    repaired = shield.run(lambda: model(x))

print("output changed by the fault:", not torch.equal(clean, broken))
print("output correct after repair:", torch.equal(clean, repaired))
for event in shield.last_report.events:
    print("repaired %s at byte %d, bits 0x%x" % (event.name, event.offset, event.xor))
