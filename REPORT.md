# The cost of a smaller GPT-2

MicroInfer asks how weight precision, cache reuse and CPU parallelism change the cost of generating a token. This first run measures GPT-2 small on an 8 GB Apple M3. All timings below are exploratory. Other jobs were active on the laptop.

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

Seven of eight prompts exceeded the stricter 0.001 intermediate-state target. I inspected the five-token prompt. Its largest final-block difference was at position 0, channel 447, where the C++ activation was 371.916. The absolute error was 0.005066, about 0.00136% of that activation. The mean absolute error across that block was 0.00000925. At block three the corresponding activation exceeded 2,465. These large activations amplify the effect of small differences in floating-point operation order. This is a possible explanation, and the absolute target remains unmet. The verifier rejects errors above 0.01 and records all block maxima in [parity.json](results/parity.json).

The release tests and scalar build with undefined-behavior checks passed locally. The local AppleClang 15 AddressSanitizer runtime failed during allocator initialization before either test ran. Linux CI runs both sanitizer checks on the tiny model. Full-model sanitizer coverage is pending.

## 3. Precision and prediction quality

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

## 5. Scope and follow-up

The remaining comparisons are an aligned llama.cpp run, measured bandwidth and compute ceilings, longer contexts and thread sweeps on an idle laptop, full test-split quality, and isolating the effect of quantizing the tied embedding. All underlying [timing rows](results/bench.jsonl) and [quality measurements](results/ppl.jsonl) are included.

To enforce the strict 0.001 criterion on the saved results, run `python tools/verify.py --audit results/parity.json --strict`. It exits nonzero for the current GPT-2 run. The same flag enforces this target on fresh traces. The tiny fixture passes and CI enforces it.
