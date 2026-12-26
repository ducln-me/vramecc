# Changelog

## 0.2.1

- Fixed: a bit flip in the small address table that the check uploads could make the kernel read unmapped memory, which
  stopped the program with a CUDA error. Every table entry now has a seal, and a damaged entry is reported instead.
- `Shield.check()` compares on the GPU and brings back two numbers instead of all sums. It is about 1.7 times as fast on
  an RTX 3090 and needs almost no extra GPU memory. The kernel itself already read memory at close to full speed.

## 0.2.0

- `Shield.generate()`: text generation with transformers models that also checks and repairs the KV cache.
- `Report.repeated` counts the forward passes that were thrown away.
- `protect()` no longer clones the weights before moving them to the GPU, which halves its peak use of RAM.

## 0.1.0

First, experimental release: `protect()`, `Shield.check()`, `Shield.run()`.
