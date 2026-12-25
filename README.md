# vramecc

Check the weights of a PyTorch model on the GPU, and repair them when bits flip.

GeForce and many other GPUs have no ECC memory. When a bit of a weight flips, the model keeps running and gives
slightly or wildly wrong results without any error. `vramecc` keeps a small check code for every 4 KiB of weights,
verifies it on the GPU in milliseconds, and restores what changed.

> **Experimental, and not a replacement for ECC.** It protects only weights and buffers that do not change during
> inference. Activations, wrong arithmetic and the memory of other programs are not covered.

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

## Options

| Argument of `protect()` | Meaning |
|---|---|
| `reference=state_dict` | For a model already on the GPU: the CPU `state_dict` it was loaded from |
| `keep_copy=False` | Do not keep a copy of the weights in RAM; then only one wrong word per 4 KiB can be repaired |
| `exclude=["*.running_*"]` | Names that change during inference |

`shield.run(forward, retries=3)` raises `UnstableMemory` instead of returning a result it cannot trust.
`shield.check()` returns a report: `report.changed` if anything differed, `report.ok` if the weights are correct
again. Call `protect()` again after loading other weights or replacing parameters.

## How it works

For each block of 1024 words $w_i$ it stores three exact integers:

$$S_0=\sum w_i,\quad S_1=\sum i\,w_i,\quad S_2=\sum i^2 w_i$$

- Up to three wrong words in a block always change one of the sums.
- One wrong word, with any number of flipped bits, can be located and restored from the sums alone. Two wrong
  words are never repaired wrongly: they are detected, and restored from the copy.
- The code costs 0.6% of the size of the weights, kept in ordinary RAM rather than on the GPU.
- The sums are computed by a small CUDA kernel that reads the weights in place. The reference stays on the CPU.

A check runs after the forward pass. A bit that flips during the pass is found then, and the pass is repeated.

## Measured

**Time of one check** on an RTX 3090 (driver 550, PyTorch 2.6), with `benchmarks/overhead.py`:

| Weights | p50 | p95 | Extra GPU memory during a check | Setup, once |
|---|---:|---:|---:|---:|
| 0.25 GiB | 0.6 ms | 0.6 ms | 2 MiB | 0.6 s |
| 1 GiB | 2.2 ms | 2.3 ms | 9 MiB | 1.8 s |
| 4 GiB | 9.5 ms | 10.6 ms | 36 MiB | 6.9 s |

**On a faulty card.** A vision model with 254 MiB of weights ran over 120 images per run on a 3090 with defective
memory. `vramecc` replaced a check that copies all weights to the CPU after every forward pass.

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

## Limits

- **Weights only.** A fault in activations or in the arithmetic itself goes unnoticed. For wrong arithmetic look at
  [sdcwatch](https://github.com/Rrocketter/sdcwatch).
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

## Contributing

Everyone is welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
