# LoRA Kernel Optimization Agent

CUDA candidate generation, correctness checks and benchmark-based selection for a LoRA operator.

## Optimization loop

The target is `Y = WX + A(BᵀX)`. The agent starts with a reference implementation, generates candidates, checks their outputs and benchmarks valid kernels. The selected implementation is written to `optimized_lora.cu`.

- `phase2/lora_agent/` contains the candidate generator, compiler, validator and selector.
- `phase1/` retains the earlier profiling components used by compatibility tests.
- `tests/local_harness.py` checks the exported operator.

## Local use

Use PyTorch with CUDA support, a compatible CUDA toolkit and a C++ compiler. Run in a scratch checkout since kernel search writes candidate files.

```bash
python3 main.py --help
python3 tests/local_harness.py --source optimized_lora.cu --d-values 512,3584
```

Run `bash run.sh` to start a search. The optional strategy advisor is off by default. Its settings include `LORA_USE_API`, `OPENAI_API_KEY`, `OPENAI_BASE_URL` and `OPENAI_MODEL`.
