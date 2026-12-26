# Contributing

Everyone is welcome to contribute. You do not need to ask first.

## Report what you see

Real faults are rare and each one teaches something. If `vramecc` caught one, or missed one, open an issue.

## Change the code or the documentation

1. Fork the repository and create a branch.
2. Make your change. Add a test if the behaviour changes.
3. Run the tests. They need no GPU, but use one if there is one:
   ```sh
   pip install -e ".[llm]"
   python -m unittest discover -s tests
   uvx ruff check .      # optional style check
   ```
4. Open a pull request. Say whether you tested on a real GPU.

After changing `vramecc/kernel.cu`, run `python tools/build_ptx.py` (needs NVIDIA's NVRTC library) and commit
the generated `vramecc/_ptx.py` too.

## Where help is needed

- Windows with a real GPU, and newer GPUs (RTX 40 and 50 series).
- Training: the check code would have to be updated after every optimizer step.
- vLLM, llama.cpp and sliding-window caches for `generate()`.
- Activations. A software check there costs much more; ideas and measurements are welcome.
- AMD GPUs: a second backend for the checksum kernel.

## License

Contributions are published under the [MIT license](LICENSE) of this project.
