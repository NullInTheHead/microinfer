# MicroInfer

[Three-minute captioned walkthrough](demo.mp4) · [Technical report](REPORT.md) · [CPU scaling](docs/scaling.md) · [FP32 parity](docs/fp32-parity.md) · [INT4 recovery study](INT4.md)

A C++17 CPU inference engine for GPT-2 small. The engine implements the transformer directly, including causal attention, a bounded KV cache, tied embeddings, blocked linear projections and a persistent thread pool. AArch64 builds use explicit NEON dot products. Python handles model export, text tokenization and independent PyTorch checks.

## Which weights should I use?

**INT8 is a practical starting point on the tested Apple M3.** Its checkpoint is about 73% smaller than FP32 and its perplexity is 0.97% higher. For a smaller checkpoint, the mixed model uses INT8 for attention and the tied embedding and fitted INT4 for MLP weights. The original and fitted four-bit exports lose substantial prediction quality. [Centering the tied embedding](INT4.md#centering-the-tied-embedding) reduced fitted INT4 perplexity from 345.71 to 36.67 on an eight-window follow-up, at the same 69.73 MiB size.

**280 complete windows · 286,440 next-token targets per configuration**

| Implementation | File size (MiB) | Perplexity |
|---|---:|---:|
| PyTorch FP32 | — | 29.9501 |
| C++ FP32 | 474.70 | 29.9511 |
| INT8 | 128.64 | 30.2415 |
| Mixed attention8 | 101.64 | 30.6924 |
| Fitted INT4 | 69.73 | 326.3244 |
| Original INT4 | 69.73 | 758.3114 |

Lower perplexity is better. These [WikiText-2 raw test results](docs/corpus.md) cover every complete, non-overlapping 1,024-token window. They exclude the final short fragment and predictions across window boundaries. The [INT4 study](INT4.md) also compares the selected mixed model on a separate slice that was excluded from policy selection.

File size and latency answer different questions. [CPU measurements](docs/scaling.md) show that a smaller model can still decode more slowly because the kernels expand compressed rows before each dot product.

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

To run the INT8 export, supply `--weights models/8.minf`. To try the mixed model, run `python tools/int4_study.py attention8 --export-only`. Then supply `--weights models/attention8.minf` to the generator.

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

**The optional [Arm FP32 build](docs/fp32-parity.md) passed the strict 0.001 hidden-state threshold on 8/8 GPT-2 prompts** on an Apple M3. Its worst error was 0.000671. The default executable used for speed and perplexity measurements passed 1/8. Both matched all 400 greedy tokens from PyTorch.

```sh
# AArch64 only. Downloads and builds pinned SLEEF 3.8.
tools/build_arm_parity.sh
THREADS=2 ENGINE=build-parity-arm/parity_arm python tools/verify.py --strict
```

- [Raw parity results](results/parity.json)
- [All complete WikiText-2 windows](docs/corpus.md)
- [One-window smoke test](results/ppl.jsonl) and [four-window regression check](results/quality.jsonl)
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
python tests/check_headlines.py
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
