# MicroInfer

[Three-minute captioned walkthrough](demo.mp4) · [Technical report](REPORT.md) · [CPU scaling](docs/scaling.md) · [INT4 recovery study](INT4.md)

A C++17 CPU inference engine for GPT-2 small. The engine implements the transformer directly, including causal attention, a bounded KV cache, tied embeddings, blocked linear projections and a persistent thread pool. AArch64 builds use explicit NEON dot products. Python handles model export, text tokenization and independent PyTorch checks.

**Does compressing a model make decoding faster?** On this M3, the first implementation made the file substantially smaller, but decoding got slower. The quantized kernels expand a row into FP32 scratch space before computing a dot product. That extra work matters when every token must read almost every row.

## Run a tiny model offline

Use CMake 3.18+, a C++17 compiler, a little-endian host and zlib development headers. No model download, GPU or Python is needed for the C++ tests.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
echo "1 3 4 5" | build/microinfer tests/tiny.minf generate 5
```

The random fixture prints `56 56 56 56 56`. It checks the computation and cannot generate meaningful prose.

## Run GPT-2 small

Use Python 3.11–3.13. Allow at least 2 GB for checkpoint files and extra space for Python dependencies.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
tools/fetch.sh
for bits in 32 8 4; do
    python tools/export.py models/$bits.minf --bits "$bits"
done
THREADS=2 python tools/generate.py "The capital of France is" --tokens 12
```

A sample greedy continuation from the FP32 model was “the capital of the French Republic, and the capital of the”. This is a base language model with no factuality or instruction tuning.

## Validate and measure

```sh
python tests/export_test.py
python tests/test_cli.py
python tools/verify.py --tiny
THREADS=3 python tools/verify.py --output results/parity.json
THREADS=3 python tools/ppl.py --windows 1 > results/ppl.jsonl
python tools/bench.py
python tools/plot.py
python tools/profile.py
python tools/roofline.py
tools/quality.sh
```

The full model matched all 400 greedy tokens from PyTorch over eight prompts. The largest last-position logit deviation was 0.000088. The strict hidden-state target of 0.001 was missed on seven prompts. [The report](REPORT.md) covers these differences, measurement limits and the INT4 quality regression.

- [Raw parity results](results/parity.json)
- [WikiText-2 sample](results/ppl.jsonl)
- [Matched WikiText-2 windows](docs/corpus.md)
- [Four-window quality check](results/quality.jsonl)
- [Timing trials](results/bench.jsonl)
- [Stage profile](results/profile.json)
- [Matched llama.cpp comparison](REPORT.md#6-a-matched-llamacpp-run)
- [Roofline measurements](results/roofline.json)

## Development checks

Python tools use Ruff at a 100-column limit. The same checks run on pushes and pull requests. C++ builds use `-Wall -Wextra -Wpedantic`, with warnings promoted to errors in CI.

```sh
python -m pip install -r requirements-dev.txt
ruff check .
ruff format --check .
clang-format --dry-run --Werror src/*.h src/*.cpp tests/*.cpp tools/*.cpp compare/*.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DWARNINGS_AS_ERRORS=ON
cmake --build build
ctest --test-dir build --output-on-failure
python tests/export_test.py
python tests/test_cli.py
python tools/verify.py --tiny --strict
python tests/check_report.py
python tests/check_quality.py
```

The report check expects the measurements recorded alongside the report. Rerunning timings in place changes the source values. Use a separate checkout for new benchmark runs or update the corresponding report tables.

## Engine interface

Each line on stdin contains a new prompt as space-separated token IDs. The context resets between lines. GPT-2 has a 1,024-token context. The CLI rejects out-of-range IDs and sequences that would overflow the cache.

| Command after weights | Output |
|---|---|
| `info` | Dimensions, tensor checksums and load time |
| `generate N` | N greedy token IDs |
| `trace` | Binary float32 embedding states, all block states and final-position logits |
| `ppl` | Summed next-token negative log likelihood and target count |
| `profile N` | Per-stage milliseconds averaged over N−1 cached decode steps |
| `bench N` | Load ms, prompt ms, mean decode ms for the remaining N−1 tokens |

Environment options are `THREADS=1..32`, `TILE=1..1024` and `CACHE=0` for full-prefix recomputation. Compile with `-DSCALAR=ON` to disable explicit NEON or `-DSANITIZE=ON` for address and undefined behavior checks.

The model format is a small teaching format. Only use trusted model files. CRC32 detects accidental damage and provides no authenticity guarantee.

## Sources and licensing

The engine and tooling are MIT licensed. Weights, tokenizer and evaluation data remain under their original terms. The scripts fetch [GPT-2 small](https://huggingface.co/openai-community/gpt2) and [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext). The repository includes only a deterministic, randomly initialized test model.
