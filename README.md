# vramecc

Check the weights and the KV cache of a PyTorch model on the GPU, and repair them when bits flip.

GeForce and many other GPUs have no ECC memory. When a bit of a weight flips, the model keeps running and gives
slightly or wildly wrong results without any error. `vramecc` keeps a small check code for every 4 KiB of weights,
verifies it on the GPU in milliseconds, and restores what changed.

> **Experimental, and not a replacement for ECC.** It protects weights and buffers that do not change during
> inference, and the KV cache of language models. Activations, wrong arithmetic and the memory of other programs are
> not covered.

## Quick start

You need PyTorch 2.2 or newer. No CUDA toolkit and nothing to compile.

```sh
pip install git+https://github.com/ducln-me/vramecc
```

```python
from vramecc import protect

model = build_model().eval()                      # still on the CPU
shield = protect(model, "cuda")                   # computes the check code, then moves the model
with torch.no_grad():
    y = shield.run(lambda: model(x))              # check after the forward pass; repair and repeat if needed
```

Or check when it suits you:

```python
report = shield.check()
for event in report.events:
    print(event.name, event.offset, hex(event.xor), event.repaired)
```

[examples/protect_model.py](examples/protect_model.py) flips a bit on purpose and shows the repair.

## Language models

With a causal language model from Hugging Face `transformers` (4.57 or newer), the KV cache is protected as well:

```python
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16).eval()   # on the CPU
shield = protect(model, "cuda")
tokens = shield.generate(tokenizer(prompt, return_tensors="pt").input_ids, max_new_tokens=256)
print(tokenizer.decode(tokens[0]))
```

Every 16 tokens it checks the weights and the whole cache. If something changed, it is repaired and the tokens since
the last good check are generated again. If the cache cannot be repaired, generation starts again from the prompt.

| Argument of `shield.generate()` | Meaning |
|---|---|
| `attention_mask` | For prompts of different length, padded on the left |
| `choose=function` | Picks the next tokens from the logits, for sampling. Default: the most likely token |
| `eos_token_id`, `pad_token_id` | Default: those of the model. `eos_token_id=[]` never stops early |
| `every=16` | Tokens between two checks |
| `retries=20` | Failures in a row before it raises `UnstableMemory` |

Other settings in the model's `generation_config`, such as a repetition penalty, are not applied. Models with
sliding-window or other special caches are refused. vLLM and llama.cpp are not supported.
[examples/generate_text.py](examples/generate_text.py) flips bits in the cache on purpose and shows the repair.

## Options

| Argument of `protect()` | Meaning |
|---|---|
| `reference=state_dict` | For a model already on the GPU: the CPU `state_dict` it was loaded from |
| `keep_copy=False` | Do not keep a copy of the weights in RAM; then only one wrong word per 4 KiB can be repaired |
| `exclude=["*.running_*"]` | Names that change during inference |

`shield.run(forward, retries=3)` raises `UnstableMemory` instead of returning a result it cannot trust.
`shield.check()` returns a report: `report.changed` if anything differed, `report.ok` if the weights are correct
again. `shield.last_report` is the report of the last `run()` or `generate()`; `repeated` counts the passes that were
thrown away. Call `protect()` again after loading other weights or replacing parameters.

## How it works

For each block of 1024 words $w_i$ it stores three exact integers:

$$S_0=\sum w_i,\quad S_1=\sum i\,w_i,\quad S_2=\sum i^2 w_i$$

- Up to three wrong words in a block always change one of the sums.
- One wrong word, with any number of flipped bits, can be located and restored from the sums alone. Two wrong
  words are never repaired wrongly: they are detected, and restored from the copy.
- The code costs 0.6% of the size of the weights, kept in ordinary RAM rather than on the GPU.
- A small CUDA kernel reads the weights in place and compares the sums with the reference, which stays in the memory of
  the host. Only the number of good blocks and the first bad one come back; if something differs, the sums are read
  again to locate it.

A check runs after the forward pass. A bit that flips during the pass is found then, and the pass is repeated.

The KV cache uses the same code. New tokens only add to the sums, so old tokens need not be read again when the cache
grows. Its code has to live on the GPU, in two copies (about 1.2% of the cache), so that a damaged code is not mistaken
for a damaged cache. There is no copy of the cache itself: one wrong word per block is repaired from the sums.

## Measured

**Time of one check** on an RTX 3090 (driver 550, PyTorch 2.6), with `benchmarks/overhead.py`:

| Weights | p50 | p95 | Extra GPU memory during a check | Setup, once |
|---|---:|---:|---:|---:|
| 0.25 GiB | 0.4 ms | 0.4 ms | < 0.1 MiB | 0.6 s |
| 1 GiB | 1.3 ms | 1.3 ms | < 0.1 MiB | 2.2 s |
| 4 GiB | 5.0 ms | 5.0 ms | < 0.1 MiB | 8.4 s |

The kernel reads memory at about 860 GB/s on this card. A kernel that only reads, with almost no arithmetic, reaches
about 885 GB/s, so there is little left to gain there. Version 0.2.0 needed 2.2 ms for 1 GiB: the rest of its time went
into copying the sums back and comparing them on the CPU.

**On a faulty card** (measured with version 0.1.0, whose check was slower). A vision model with 254 MiB of
weights ran over 120 images per run on a 3090 with defective memory. `vramecc` replaced a check that copies all weights
to the CPU after every forward pass.

| Faulty region held by [vramhold](https://github.com/ducln-me/vramhold), 3 runs each | Copy and compare | vramecc |
|---|---:|---:|
| Time of one check, p50 | 30 ms | 1.5 ms |
| Time per image, mean | 213 ms | 181 ms |

| Nothing held, 6 runs each | Copy and compare | vramecc |
|---|---:|---:|
| Time of one check, p50 | 30 ms | 2.7 ms |
| Time per image, mean | 356 ms | 305 ms |
| Images with at least one repeated pass | 51% | 55% |

- In two extra runs, the full comparison ran first and `vramecc` second. All 188 changes that the comparison saw
  were also found by `vramecc`.
- Without the hold, `vramecc` saw as many faults per run as the comparison (mean 155 against 145, within the spread
  between runs).
- **Some images still differ** from the usual result, about 5% without the hold, with either check: the faults also
  hit data that is not protected. With the hold this dropped to 1 of 360 for each.

**Text generation on the same faulty card**, with `benchmarks/generate.py`: 1024 tokens of prompt, 384 new tokens, 3
batches per run, 2 runs per row, version 0.2.0. "Changed" means different from the text of a run without faults.

| Model, batch | Faulty region | Mode | Sequences changed | Faults repaired | Time per token step |
|---|---|---|---:|---:|---:|
| Qwen2.5-1.5B, 8 | held | plain | 0 of 48 | | 17.1 ms |
| | held | protected | 0 of 48 | 0 | 17.8 ms |
| | not held | plain | **40 of 48** | | 17.1 ms |
| | not held | protected | **0 of 48** | 90 | 26.1 ms |
| Qwen2.5-7B, 4 | held | plain | 0 of 24 | | 31.9 ms |
| | held | protected | 0 of 24 | 44 | 46.4 ms |
| | not held | plain | 0 of 24 | | 31.9 ms |
| | not held | protected | 0 of 24 | 55 | 48.2 ms |

- Without faults, protection costs about 4% for the 1.5B model. With faults it costs more, because tokens are
  generated again.
- The 7B model fills most of the card, so it also met faults outside the region that was held. Two faults in its cache
  could not be repaired in place; generation started again from the prompt and gave the same text. The unprotected 7B
  runs gave the same text too, so these runs show that repairs work, not that they were needed.
- Repeated with version 0.2.1 and the 1.5B model, not held: 0 of 48 sequences changed after 45 repairs, against 16 of 24
  without protection. Without faults a token step took 17.5 ms, 0.3 ms less than with 0.2.0 on the same day.
- Most faults were in the weights: 173 of 189. The cost for the 7B model without faults was not measured.

## Limits

- **Weights and KV cache only.** A fault in activations or in the arithmetic itself goes unnoticed. For wrong
  arithmetic look at [sdcwatch](https://github.com/Rrocketter/sdcwatch).
- A KV entry that is damaged before its check code is computed, right after the step that wrote it, is not noticed.
- A fault that appears and vanishes between two checks, or that only affects one read, can be missed.
- The result of a pass that used a damaged weight must be thrown away; `run()` does this for you.
- Not a defence against deliberate attacks: someone who can change weights can also change them consistently.
- Inference only. Training changes the weights at every step.
- `check()` assumes the model ran on the current CUDA stream; synchronize other streams first.
- Memory that keeps failing should be avoided as well: see [vramhold](https://github.com/ducln-me/vramhold).

## Related work

Checksums for memory are old, and so is software ECC on GPUs: see
[Software-based ECC for GPUs](https://hgpu.org/?p=2928) (2009). For model weights there is research on detecting
attacks and faults, such as [RADAR](https://arxiv.org/abs/2101.08254),
[WeightSentry](https://dl.acm.org/doi/full/10.1145/3768725.3768734) and [LM-Fix](https://arxiv.org/abs/2511.02866),
and [sdcwatch](https://github.com/Rrocketter/sdcwatch) can fingerprint weights. `vramecc` is a small library that
checks every bit exactly on the GPU and puts the right value back.

For the KV cache, [arXiv 2604.17249](https://arxiv.org/abs/2604.17249) studies bit flips in shared cache blocks and
detects them with checksums.

## Contributing

Everyone is welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
