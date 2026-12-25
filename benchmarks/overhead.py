#!/usr/bin/env python3
"""Time Shield.check() on models of several sizes. usage: overhead.py [weights_in_GiB ...]"""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vramecc import protect  # noqa: E402


def build(gib):
    layers = max(1, round(gib * 1024 / 16))  # 16 MiB each
    return torch.nn.Sequential(*[torch.nn.Linear(2048, 2048, bias=False) for _ in range(layers)]).eval()


def main():
    torch.manual_seed(0)
    for gib in [float(a) for a in sys.argv[1:]] or [0.25, 1, 4]:
        start = time.perf_counter()
        shield = protect(build(gib), "cuda")
        setup = time.perf_counter() - start
        times = []
        for _ in range(30):
            torch.cuda.synchronize()
            start = time.perf_counter()
            shield.check()
            times.append(1000 * (time.perf_counter() - start))
        times.sort()
        allocated = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        shield.check()
        extra = torch.cuda.max_memory_allocated() - allocated
        print("%s: %.2f GiB weights, check p50 %.2f ms p95 %.2f ms, extra memory during a check %.1f MiB, "
              "setup %.1f s" % (torch.cuda.get_device_name(), shield.bytes / 2**30, times[15], times[28],
                                extra / 2**20, setup))
        del shield
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
