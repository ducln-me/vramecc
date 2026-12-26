# Changelog

## 0.2.0

- `Shield.generate()`: text generation with transformers models that also checks and repairs the KV cache.
- `Report.repeated` counts the forward passes that were thrown away.
- `protect()` no longer clones the weights before moving them to the GPU, which halves its peak use of RAM.

## 0.1.0

First, experimental release: `protect()`, `Shield.check()`, `Shield.run()`.
