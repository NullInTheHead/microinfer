# GPT-2 replay on two CPU engines

At 128 prompt tokens and 128 decode steps, MicroInfer delivered **74.9 tokens/s**
with Q4_0. llama.cpp delivered **264.1 tokens/s** using the same weights.
The ratio of llama.cpp to MicroInfer throughput was 3.52× on this run.

## Two threads, 128 prompt tokens and 128 decode steps

| Format | Engine | Prefill tok/s | Decode tok/s | Warm TTFT ms | Peak MiB |
|---|---|---:|---:|---:|---:|
| F32 | MicroInfer | 230.8 | 69.5 | 554.54 | 552.3 |
| F32 | llama.cpp | 349.6 | 95.8 | 366.17 | 553.1 |
| Q8_0 | MicroInfer | 211.9 | 71.6 | 604.02 | 204.4 |
| Q8_0 | llama.cpp | 954.6 | 172.8 | 134.12 | 251.5 |
| Q4_0 | MicroInfer | 215.9 | 74.9 | 592.82 | 148.4 |
| Q4_0 | llama.cpp | 893.0 | 264.1 | 143.36 | 192.5 |

Each process begins with one warm-up, recorded separately and excluded
from the summary. The two-thread 128-token condition runs at both ends of the
session, reversing the order of formats and engines.
The table uses the median elapsed time across six measured trials per engine
and format. Rates divide the token count by that median. Warm time to first
token includes prefill and greedy selection. Model loading, tokenization,
cache reset and prompt preparation are outside the timer. Peak resident memory
is the larger of the two timing processes’ high-water marks from `getrusage`,
including the loaded model, cache and warm-up. The separate loss process is excluded.

## Decode speed by thread count and initial context

All values are tokens per second. The last two columns show the independent
two-thread, 128-token measurements used for the pooled column. Other settings
have three measured trials each. Variation between the opening and closing
measurements shows why small differences on this shared laptop are inconclusive.

| Format | Engine | 1 thread, 128 | 2 threads, 16 | 2 threads, 128 | 2 threads, 512 | 128 opening | 128 closing |
|---|---|---:|---:|---:|---:|---:|---:|
| F32 | MicroInfer | 56.9 | 88.4 | 69.5 | 44.4 | 64.9 | 76.8 |
| F32 | llama.cpp | 49.5 | 66.9 | 95.8 | 65.0 | 70.7 | 101.9 |
| Q8_0 | MicroInfer | 48.3 | 81.2 | 71.6 | 46.4 | 67.4 | 76.5 |
| Q8_0 | llama.cpp | 160.9 | 216.2 | 172.8 | 142.8 | 174.0 | 164.9 |
| Q4_0 | MicroInfer | 47.5 | 85.7 | 74.9 | 58.2 | 66.5 | 83.4 |
| Q4_0 | llama.cpp | 170.0 | 343.4 | 264.1 | 174.5 | 214.5 | 287.6 |

Each run consumes the same 128 continuation IDs from positions 512–639 of
the first WikiText-2 raw test window. Its prompt ends at position 511 and
contains 16, 128 or 512 tokens. Each decode step feeds a fixed observed token
and produces vocabulary logits. Token selection is outside the decode timer.
This avoids different greedy outputs changing subsequent inputs. The harness
uses both engines’ C++ APIs directly to hold the inputs fixed.

## Prompt processing by thread count and initial context

Each cell gives **prefill tokens per second / warm time to first token in ms**.
A longer prompt can improve throughput through weight reuse while increasing the
wait for the first token.

| Format | Engine | 1 thread, 128 | 2 threads, 16 | 2 threads, 128 | 2 threads, 512 |
|---|---|---:|---:|---:|---:|
| F32 | MicroInfer | 178.7 / 716.1 | 278.5 / 57.5 | 230.8 / 554.5 | 232.7 / 2200.2 |
| F32 | llama.cpp | 196.5 / 651.4 | 322.6 / 49.6 | 349.6 / 366.2 | 340.6 / 1503.2 |
| Q8_0 | MicroInfer | 180.1 / 710.9 | 234.5 / 68.3 | 211.9 / 604.0 | 194.2 / 2636.6 |
| Q8_0 | llama.cpp | 584.4 / 219.1 | 1036.7 / 15.5 | 954.6 / 134.1 | 809.0 / 632.9 |
| Q4_0 | MicroInfer | 149.3 / 857.4 | 237.6 / 67.4 | 215.9 / 592.8 | 212.9 / 2405.3 |
| Q4_0 | llama.cpp | 495.2 / 258.5 | 978.5 / 16.4 | 893.0 / 143.4 | 773.8 / 661.7 |

## Next-token loss on one matched window

| Engine | F32 | Q8_0 | Q8_0 change | Q4_0 | Q4_0 change |
|---|---:|---:|---:|---:|---:|
| MicroInfer | 16.7558 | 16.7639 | +0.05% | 104.3192 | +522.58% |
| llama.cpp | 16.7557 | 17.1228 | +2.19% | 121.5706 | +625.55% |

Perplexity is exp(total negative log likelihood / 1,023). Percent changes use
each engine’s own full-precision baseline. All 1,024 input IDs are identical
and the KV cache starts empty. These results isolate this comparison on one
window. The [280-window study](corpus.md) evaluates different quantizers.

## What is matched

- [MicroInfer 1cac086](https://github.com/NullInTheHead/microinfer/tree/1cac08693d987536810e561a3bc3b5df007ca352)
  and [llama.cpp 4663bd3](https://github.com/ggml-org/llama.cpp/tree/4663bd353c61c1136cd8a97b9908755e4ab30cec).
  The [replay driver](../compare/replay.cpp) is shared by both executables.
- macOS-27.0.1-arm64-arm-64bit-Mach-O. Apple clang version 15.0.0 (clang-1500.3.9.4).
  Both use CPU-only native release code, a 1,024-position FP32 KV cache,
  no external BLAS and the same thread count for prefill and decode.
  MicroInfer uses a tile size of 64. llama.cpp disables mmap and uses a
  1,024-token logical batch. [Build flags](../compare/prepare.sh).
- Start from one GPT-2 small F32 export. Run the pinned `llama-quantize --pure`
  for F16, Q8_0 and Q4_0. F16 is conversion-only. Import both quantized GGUFs
  into MINF, preserving signed scales and rearranging the Q4_0 split-half
  offset codes into adjacent signed nibbles. The [importer](../compare/import_quantized.py)
  compared all 123,532,032 quantized values per format with GGUF dequantization.
  The original MicroInfer INT4 export uses a different quantizer and layout.
  Both imported MINF files preserve the GGML quantizer’s original output.
  Each runner verifies all token IDs are in the GPT-2 vocabulary.

## Interpreting the gap

**Verified in source.** MicroInfer [expands compressed rows](../src/weights.h)
before a floating-point dot product. The pinned ggml
[CPU dispatch table](https://github.com/ggml-org/llama.cpp/blob/4663bd353c61c1136cd8a97b9908755e4ab30cec/ggml/src/ggml-cpu/ggml-cpu.c#L268-L308)
registers Q8_0 activation dot products for both Q4_0 and Q8_0 weights.

**Plausible explanation.** Direct integer dot products can save conversion
work and temporary memory traffic on each decode step. Activation rounding
can also change next-token loss even when stored weights agree. This comparison
does not isolate those effects from threading, packing or other kernel choices.
A follow-up would time a fixed projection with and without fused unpacking.

For FP32, both programs multiply floats directly. Differences in prompt throughput
could reflect matrix tiling and worker scheduling. MicroInfer partitions output
rows across a persistent pool. A profiler tracing both programs on an otherwise
idle machine would help separate these effects. The memory numbers also include
each library’s scratch space, so a change in peak RSS cannot be attributed solely
to compressed model size.

## Reproduce

Follow the [README](../README.md) model setup, install `compare/requirements.txt`
and run `tools/reproduce.sh matched`. Interrupted cells restart from the last
atomic checkpoint in `scratch/matched/sweep.json`. Verify this published report
with `python compare/report.py --check` using only the Python standard library.

[Raw losses, warm-ups, timed trials and fingerprints](../results/matched.json)
