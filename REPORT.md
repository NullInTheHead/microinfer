# The cost of a smaller GPT-2

MicroInfer asks how weight precision, cache reuse and CPU parallelism change the cost of generating a token. The experiments use GPT-2 small on a shared 8 GB Apple M3. Timings are exploratory. Section 6 compares the two engines on identical input tokens, with the full timing data and limitations in the [replay study](docs/matched.md).

## Current quality results

**280 complete windows · 286,440 next-token targets per configuration**

| Implementation | File size (MiB) | Perplexity |
|---|---:|---:|
| PyTorch FP32 | — | 29.9501 |
| C++ FP32 | 474.70 | 29.9511 |
| INT8 | 128.64 | 30.2415 |
| Mixed attention8 | 101.64 | 30.6924 |
| Centered INT4 | 69.73 | 33.7608 |
| Fitted INT4 | 69.73 | 326.3244 |
| Original INT4 | 69.73 | 758.3114 |

The [original study](docs/corpus.md) measures six configurations on the same WikiText-2 raw test stream. A [separate centered INT4 run](docs/centered.md) uses the same token, engine and target counts. Removing the shared vocabulary mean before quantization reduced perplexity from 326.3244 to 33.7608 without adding any bytes. The remaining 12.72% penalty can still matter for generation. Lower perplexity indicates better next-token prediction. INT8 reduces checkpoint size from 474.70 to 128.64 MiB with a 0.97% perplexity increase. Mixed attention8 retains INT8 attention and token weights with fitted INT4 MLPs. The [disjoint confirmation](INT4.md) explains how this configuration was selected.

Sections 3 and 10 preserve the original one-window smoke test and four-window regression test. Use the table above for corpus comparisons. The [newer CPU scaling measurements](docs/scaling.md) include the vectorized conversion path described in section 8.

## 1. From token IDs to logits

The model has 12 blocks, 12 attention heads of width 64, a vocabulary of 50,257 and a hidden width of 768. For a five-token prompt the input is a 5 × 768 matrix. Each row adds a learned position vector to a token vector. Each block applies two residual updates.

1. Normalize each row and compute 5 × 2,304 concatenated queries, keys and values. Each head attends to the preceding positions and its own position. The implementation restricts the score loop to this prefix before normalizing, so future positions contribute no probability mass. Join the 12 head outputs, project to width 768 and add the result to the residual.
2. Normalize again, expand to 5 × 3,072, apply the tanh approximation to GELU, project to width 768 and add the result to the residual.

For generation, the engine normalizes the last position and scores it against every token embedding. Tying these weights saves a second 50,257 × 768 matrix. A fixed-capacity cache stores K and V as FP32 for every layer. The full allocation takes 2 × 12 × 1,024 × 768 × 4 bytes, or 72 MiB. The uncached comparison recomputes the prefix using the same allocation.

The exporter transposes GPT-2's input-major Conv1D weights once so each output's reduction dimension is contiguous. The token embedding is already output-major. MINF v1 stores a little-endian header with magic, version, width, head count, layer count, vocabulary and context. Tensors then appear in model order, each preceded by bit width, byte count and CRC32. Dimensions are derived from the header. The reader caps them at GPT-2 small's dimensions.

## 2. Correctness before speed

The PyTorch harness reads the original safetensors weights. It uses scaled dot-product attention, layer normalization, GELU and matrix multiplication from PyTorch. The C++ path uses the exported tensors and its own kernels. This comparison checks the conversion as well as the forward pass.

| Check | Observation |
|---|---|
| Random tiny model | Four 50-token continuations agreed with PyTorch |
| GPT-2 small | Eight 50-token continuations agreed exactly |
| Worst final-position logit difference | 0.00008774 |
| Worst intermediate absolute difference | 0.005066 |
| Cached vs recomputed tiny logits | Absolute error ≤ 0.0001 at sampled prefixes, including full context |
| Tiny model bounds and corrupted weights | Rejected as expected |

In the default engine, seven of eight prompts exceeded the stricter 0.001 intermediate-state target. I inspected the five-token prompt. Its largest final-block difference was at position 0, channel 447, where the C++ activation was 371.916. The absolute error was 0.005066, about 0.00136% of that activation. The mean absolute error across that block was 0.00000925. At block three the corresponding activation exceeded 2,465. These large activations amplify the effect of small differences in floating-point operation order. The default engine remains above the absolute target. The verifier rejects errors above 0.01 and records all block maxima in [parity.json](results/parity.json).

The [optional Arm build](docs/fp32-parity.md) passed the same 0.001 test on all eight prompts with a worst hidden-state error of 0.000671. All 400 generated tokens still agreed. The worst logit difference rose to 0.000229. The speed and perplexity results here continue to use the default engine.

The release tests and scalar build with undefined-behavior checks passed locally. The local AppleClang 15 AddressSanitizer runtime failed during allocator initialization before either test ran. Linux CI runs both sanitizer checks on the tiny model. A separate full-checkpoint smoke test on [501d110](https://github.com/NullInTheHead/microinfer/commit/501d110) passed with UndefinedBehaviorSanitizer on macOS. With the same prompt, each of four exports produced ten matching token IDs in the checked and standard builds. This single-prompt comparison covers generation only. AddressSanitizer coverage on the full checkpoints remains open.

To repeat after building the standard engine and exporting the four checkpoints, run this in Bash from the repository root.

```bash
set -eu
cmake -S . -B build-ubsan -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_FLAGS="-fsanitize=undefined -fno-omit-frame-pointer" -DWARNINGS_AS_ERRORS=ON
cmake --build build-ubsan --parallel 2
export UBSAN_OPTIONS=halt_on_error=1 THREADS=2 TILE=64
ctest --test-dir build-ubsan --output-on-failure
ENGINE=build-ubsan/microinfer python tests/test_cli.py
for fmt in 32 8 attention8 fit4-centered; do
    for exe in build build-ubsan; do
        echo '15496 11 703 389 345' | "$exe/microinfer" "models/$fmt.minf" generate 10 > "$exe/$fmt.ids"
    done
    cmp "build/$fmt.ids" "build-ubsan/$fmt.ids"
done
```

## 3. Initial one-window smoke test

The first 1,024 GPT-2 tokens from the WikiText-2 raw test split form one context. Rows are joined by two newlines. Each position except the first is scored from its left context. The value below is exp(total negative log likelihood / 1,023). A larger run can use `python tools/ppl.py --windows 0` to score all complete, nonoverlapping windows with stride 1,024. The final incomplete window is discarded.

| Implementation | Model file, MiB | Sample perplexity | Decode ms/token |
|---|---:|---:|---:|
| PyTorch FP32 | — | 16.7553 | — |
| C++ FP32 | 474.7 | 16.7558 | 16.91 |
| C++ INT8 | 128.6 | 16.8665 | 92.54 |
| C++ INT4 | 69.7 | 196.3877 | 95.43 |

FP32 agrees with PyTorch within 0.004% on this window. INT8 cut file size by about 73% with a 0.66% perplexity increase. INT4 caused a severe regression. This sample does not establish quality across the full dataset. I would use FP32 for this machine when latency matters.

Each block of 32 weights shares a binary16 scale. Round-to-nearest signed symmetric quantization uses limits ±127 or ±7. Two INT4 codes share a byte, low nibble first. The tied token table and all large linear projections are quantized. Positions, biases and normalization parameters retain FP32. Tests check signed unpacking and reconstruction error against half a step with an allowance for scale rounding.

The kernel converts each compressed row to floating point, then computes its dot product. Decode processes one position at a time, so every conversion serves just one row of input. Prefill can amortize conversion over a prompt tile. A fused vectorized decode kernel would be the next experiment.

## 4. Cache and parallelism

![M3 timing trials](results/cpu.png)

The timing harness uses a repeated token (15496), one warm-up and three trials per configuration. Prefill includes the first next-token distribution. Each decode timing averages the next four greedy steps. Model loading, tokenizer and Python startup are excluded. The chart shows medians and interquartile ranges. The median reduces the influence of a single scheduling stall, though three trials still offer limited precision.

| FP32 configuration | 8-token prefix, ms/token | 32-token prefix, ms/token |
|---|---:|---:|
| Two threads, recompute | 129.17 | 467.95 |
| One thread, cache | 31.77 | 26.51 |
| Two threads, cache | 20.65 | 16.91 |
| Two threads, cache, final repeat | 17.09 | 18.76 |

The cache effect is large at both lengths. With two threads, each linear layer distributes output rows across the caller and one persistent worker. During prefill, the attention loop also splits work across positions. During single-token decode the attention loop uses one thread. The two-thread cache baseline showed a coefficient of variation of 22% at 32 tokens, rising to 82% in the final repeat. These results support the qualitative cache finding but a quieter machine and longer runs are necessary for dependable throughput estimates.

A prompt tile of 32 gave a median 344.86 ms for prefill versus 571.51 ms at tile 1. Tile 64 touches the same prompt rows as tile 32 at this length and took 538.80 ms. That discrepancy illustrates timing noise. The tile sweep cannot establish an optimal size.

The second axis label shows the input footprint for a width-768 FP32 projection. At 16 prompt positions this panel uses 48 KiB. At 32 it uses 96 KiB, above the 64 KiB L1 data cache reported by the [hardware probe](results/hardware.json). Both fit inside the reported 4 MiB L2. This arithmetic excludes weight and output rows. The probe provides system values, and the benchmark did not pin workers to a specific Apple M3 core type. No cache miss counts were measured.

## 5. Scope and follow-up

A useful follow-up would repeat the [context and thread sweeps](docs/scaling.md) on an idle laptop. The [precision study](INT4.md) changes the shared token embedding and output projection together. All underlying [timing rows](results/bench.jsonl) and [quality measurements](results/ppl.jsonl) are included.

To enforce the strict 0.001 criterion on the saved results, run `python tools/verify.py --audit results/parity.json --strict`. It exits nonzero for the default engine. Substitute `docs/arm-fp32.json` to audit the passing Arm run. The same flag enforces this target on fresh traces. The tiny fixture passes and CI enforces it.

## 6. A matched llama.cpp run

### Fixed continuation on the two CPU engines

The [matched benchmark](docs/matched.md) replays 128 prompt tokens and 128 identical continuation IDs on [MicroInfer 1cac086](https://github.com/NullInTheHead/microinfer/tree/1cac08693d987536810e561a3bc3b5df007ca352) and [llama.cpp b5001](https://github.com/ggml-org/llama.cpp/tree/4663bd353c61c1136cd8a97b9908755e4ab30cec). Both ran on the same plugged-in Apple M3 with two CPU threads. Each row combines three timed trials at the beginning and three at the end of the session, excluding two warm-ups.

| Format | Engine | Prefill tok/s | Decode tok/s | Warm TTFT ms | Peak MiB |
|---|---|---:|---:|---:|---:|
| F32 | MicroInfer | 230.8 | 69.5 | 554.54 | 552.3 |
| F32 | llama.cpp | 349.6 | 95.8 | 366.17 | 553.1 |
| Q8_0 | MicroInfer | 211.9 | 71.6 | 604.02 | 204.4 |
| Q8_0 | llama.cpp | 954.6 | 172.8 | 134.12 | 251.5 |
| Q4_0 | MicroInfer | 215.9 | 74.9 | 592.82 | 148.4 |
| Q4_0 | llama.cpp | 893.0 | 264.1 | 143.36 | 192.5 |

llama.cpp decoded Q4_0 at 3.52× the MicroInfer rate. The corresponding ratios were 2.41× for Q8_0 and 1.38× for FP32. The [importer](compare/import_quantized.py) preserved all 123,532,032 quantized weights for each paired format. MicroInfer expands these weights and multiplies in FP32. The pinned ggml backend supports integer dot products with quantized activations. This is a plausible contributor to the speed gap. Separate kernel tests would be needed to measure its contribution.

The paired quality check used the same 1,023 next-token targets in both programs. FP32 perplexity agreed to within 0.001. Both engines lost substantial accuracy with pure Q4_0. This quantizer differs from the centered INT4 export in the full-corpus table.

See the [thread and context tables](docs/matched.md) for 16-, 128- and 512-token prompts, a one-thread control, first-token latency, peak memory and changes in perplexity. This was a shared laptop. A local demo preview overlapped part of the 512-token MicroInfer Q8_0 measurement. The three trials remain in the [raw data](results/matched.json). Treat this cell and small timing differences cautiously.

### Earlier short greedy trial

The [comparison driver](compare/llama_driver.cpp) uses the CPU API from [llama.cpp b5001](https://github.com/ggml-org/llama.cpp/tree/4663bd353c61c1136cd8a97b9908755e4ab30cec). The engine under test is MicroInfer 1e9fca1. The GGUF exporter repackages the same FP32 and Q8_0-compatible bytes as the MINF files, including identical scale values and codes. Both engines run two threads with a 1,024-position FP32 cache, CPU only, no external BLAS. Both receive the five GPT-2 token IDs for “The capital of France is” and return 17 greedy tokens. One warm-up precedes five measured trials. The first token comes from prompt evaluation and the next 16 are timed as decode.

| Engine | Precision | Median prefill ms | Median decode ms/token |
|---|---|---:|---:|
| MicroInfer | FP32 | 67.20 | 32.80 |
| llama.cpp | FP32 | 64.28 | 33.67 |
| MicroInfer | INT8 | 118.93 | 99.87 |
| llama.cpp | Q8_0 | 26.21 | 11.21 |

The FP32 continuations agree exactly. The timing difference is small relative to the noise on this shared laptop. The INT8 gap is substantial. MicroInfer converts rows back to FP32 and uses FP32 activations. The [ggml CPU type table](https://github.com/ggml-org/llama.cpp/blob/4663bd353c61c1136cd8a97b9908755e4ab30cec/ggml/src/ggml-cpu/ggml-cpu.c#L300-L303) registers Q8_0 dot products with quantized activations. Input rounding is one plausible reason for the different greedy choices beginning at token four. This means the two runs use the same prompt, lengths and weights but differ in later token IDs. The [trial data](results/llama.jsonl) retains both sequences. The fixed continuation above removes this divergence from the measured inputs.

To reproduce, install `python -m pip install -r compare/requirements.txt` after the main requirements and run `compare/run.sh` from the project root with the FP32 and INT8 model exports present. The script clones a pinned llama.cpp tag, builds the static CPU library, writes two GGUF files and executes the paired harness. Allow an additional 1 GB of scratch space.

## 7. How close does decode get to the bandwidth limit?

![Projection roofline](results/roofline.png)

Run `python tools/roofline.py` after building the release targets. The [raw measurements](results/roofline.json) place three trials per format next to two empirical ceilings. The bandwidth test rotates three arrays of 16,777,216 floats through a STREAM-style triad. Logical traffic is 12 bytes per element. The compute test performs two million iterations of eight independent four-lane NEON fused multiply-adds per worker. Both use the fastest of five warmed trials. Worker dispatch is included.

| Workers | Triad GB/s | FMA GFLOP/s |
|---|---:|---:|
| One | 24.44 | 17.13 |
| Two | 21.07 | 25.02 |

Each position's linear projections contribute 12 × 12 × 768² weights. The vocabulary projection adds another 50,257 × 768. The model counts two operations per multiply-add and a single read of each weight. At prefill only the last row goes through the vocabulary projection. The denominator includes normalization, attention and other work omitted from the numerator. These effective projection rates are estimates. They do not measure DRAM transactions directly.

| Case | FLOP/byte | Effective GFLOP/s | Ideal weight traffic / triad |
|---|---:|---:|---:|
| FP32 decode | 0.50 | 8.19 | 77.8% |
| FP32 prefill | 11.16 | 15.73 | 6.7% |
| INT8 decode | 1.88 | 2.77 | 7.0% |
| INT4 decode | 3.56 | 1.83 | 2.4% |

FP32 decode is consistent with substantial bandwidth pressure. Prefill amortizes each weight across 32 input positions. The lower quantized rates suggest that row conversion is expensive enough to offset the reduced traffic. In a pilot that reused timings from another session, the FP32 traffic estimate exceeded the measured triad rate. The harness now runs inference and ceiling measurements together. Shared-machine scheduling still affects results, as seen in the single-worker triad exceeding the two-worker result.

## 8. Testing the conversion hypothesis

The measurements above use scalar weight expansion with a NEON dot product. The new default on AArch64 expands 32 codes at once. A signed shift extracts the high nibble, paired left and arithmetic right shifts sign-extend the low nibble, and ZIP instructions restore their original order. A sequence of widening operations converts signed bytes to float32. The dot product and scale values stay unchanged.

| Format | Scalar expansion, ms/token | NEON expansion, ms/token | Median ratio |
|---|---:|---:|---:|
| INT8 | 99.50 | 59.18 | 1.68× |
| INT4 | 154.33 | 50.73 | 3.04× |

The [paired runs](results/unpack.jsonl) use an eight-token prompt, two threads, one warm-up and five trials of four decode steps. Both precisions produced byte-identical hidden states and final logits across implementations on the prompt. The kernel test also checks exact equality against scalar unpacking on random blocks. The INT8 vector trials varied from 36 to 215 ms per token, so these ratios warrant a longer repeat on an idle system. Faster expansion does not correct the INT4 quality loss.

To repeat on an AArch64 machine, build the ordinary release first and then run these commands.

```sh
cmake -S . -B build-unpack -DCMAKE_BUILD_TYPE=Release -DSCALAR_UNPACK=ON
cmake --build build-unpack
python tools/unpack_trials.py
```

For the earlier scalar-expansion benchmarks, configure the main build with `-DSCALAR_UNPACK=ON`. Return to the default with `-DSCALAR_UNPACK=OFF`.

## 9. Where does decode spend time?

The `profile` subcommand collects per-stage wall time during cached decode with a monotonic clock. The [profile script](tools/profile_decode.py) warms up once and reports five FP32 trials using two CPU threads, the same five-token prompt as the earlier short trial and 16 decode steps. It excludes prompt evaluation, output sampling and tokenization.

In the trial with median total latency (50.03 ms/token), the MLP accounted for 48.82%, attention including its projections for 29.93%, and the vocabulary projection for 20.79%. Layer normalization took 0.28%. The remaining 0.18% includes embedding lookup and temporary copies. The [complete profile](results/profile.json) measures a separate instrumented run on a shared machine. Its wall time includes scheduling stalls and timing overhead. The fractions support prioritizing matrix projection performance over optimizing normalization.

## 10. Four-window regression check

The [four-window run](results/quality.jsonl) extends the original sample to the first four contiguous, nonoverlapping contexts from the same WikiText-2 raw test stream. Each window has 1,024 tokens. The cache resets between windows, yielding 4,092 targets. The program sums negative log likelihood across all targets before exponentiation.

| Implementation | Four-window perplexity |
|---|---:|
| PyTorch | 28.2148 |
| FP32 | 28.2157 |
| INT8 | 28.5251 |
| INT4 | 682.1969 |

The FP32 deviation from PyTorch is 0.0032%. INT8 increases perplexity by 1.10% versus FP32. INT4 reaches 24.18 times the FP32 perplexity. This supports keeping INT4 experimental. These four contexts still cover only a small part of the test split and include the initial window.

Run `tools/quality.sh` to repeat with two threads and a tile size of 64. The script keeps the prior results until all four measurements pass structural validation and FP32 agrees within 1% relative error. CI validates the saved measurements without fetching the dataset or model weights.


## 11. What broke and how to check it

| Observation | Cause or evidence | Check or next step |
|---|---|---|
| Greedy tokens matched while seven prompts missed the hidden-state tolerance. | Reordering FP32 reductions changed residual updates. | Compare every block with `--strict`. The [Arm path](docs/fp32-parity.md) passes all eight prompts. |
| A smaller checkpoint decoded slowly. | Every compressed row expands to FP32 before the dot product. | Compare scalar and NEON expansion on the same weights. Then isolate fused integer dots. |
| Fitting scales left pure INT4 perplexity above 300. | The shared token table was sensitive to this quantizer. | Center the table before fitting and verify the sum of token and position vectors before quantization. |
| The first INT8 comparison followed different text after token four. | Greedy choices diverged. Each subsequent step then saw different inputs. | Replay a fixed observed continuation and measure prediction quality separately. |
| A direct Q4_0 byte copy would decode the wrong values. | GGML splits low and high nibbles between block halves and can store a negative scale. MINF uses adjacent signed nibbles. | Check every byte pattern and dequantize every imported block against the pinned GGUF implementation. |
| One nominal bandwidth estimate exceeded the measured ceiling. | The initial comparison reused timings collected in different sessions. | Measure the triad and kernels together and compare opening and closing controls. |

The next performance experiment should compare an isolated integer projection with the current FP32 expansion on exactly the same activations and weights. That would separate any arithmetic benefit from model loading and scheduling. The current CPU results do not establish performance on other processors, models or user workloads.
