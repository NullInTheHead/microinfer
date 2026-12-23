# CPU scaling and component comparisons

On this Apple M3 run the lowest median FP32 decode latency was **14.68 ms/token**
with **4 workers** for a 16-token prompt. Repeating the two-worker control at the end
changed its median from 26.48 to 21.82 ms/token (-17.6%).
Treat small differences cautiously. This shared 8 GB laptop was running other work.

![CPU scaling with trial ranges](../results/scaling.svg)

## Which changes help?

Each row keeps the preceding change. The initial run uses one worker, one prompt position per
tile and no explicit vector intrinsics. The next row enables cache reuse. The ratio is the
previous row's decode time divided by the current row's time. A value above one means faster
decoding. All five rows use FP32 and a 16-token prompt.

| Change | Prefill ms | Decode ms/token | Relative to previous |
|---|---:|---:|---:|
| Full-prefix recomputation | 3722.79 | 4482.69 | — |
| Reuse keys and values | 2305.00 | 219.18 | 20.45× |
| Process up to 32 prompt positions per weight row | 2304.72 | 200.41 | 1.09× |
| Use the NEON dot product | 351.03 | 52.35 | 3.83× |
| Use two workers | 183.00 | 26.48 | 1.98× |

With cached single-token decode, a larger prompt tile can reuse weights during prefill but
cannot reuse them across future tokens. The prefill ratio for the tile change was
1.00×. The cache ratio was 20.45×
for decode. The scalar build disables explicit NEON. Compiler optimizations remain enabled.
The scalar prefill ranges overlap, so these trials do not establish a clear tile effect.

## Workers at fixed prompt length

All rows use the optimized FP32 binary, a 32-position tile and a 16-token prompt.
The caller counts as a worker.

| Setting | Prefill ms | Decode ms/token | Decode tokens/s | Min–max ms/token |
|---|---:|---:|---:|---:|
| 1 | 351.03 | 52.35 | 19.10 | 34.11–53.06 |
| 2 | 183.00 | 26.48 | 37.76 | 22.35–54.47 |
| 4 | 116.99 | 14.68 | 68.13 | 13.09–30.64 |
| 8 | 70.93 | 14.88 | 67.22 | 9.63–15.81 |

## Prompt length at fixed worker count

Two workers process a longer prefix while keeping the four measured decode steps fixed.
Prefill includes the initial vocabulary projection. Decode still reads the cached prefix.

| Setting | Prefill ms | Decode ms/token | Decode tokens/s | Min–max ms/token |
|---|---:|---:|---:|---:|
| 16 | 183.00 | 26.48 | 37.76 | 22.35–54.47 |
| 64 | 652.65 | 71.46 | 13.99 | 21.34–214.64 |
| 128 | 1342.80 | 25.69 | 38.92 | 18.91–40.95 |
| 256 | 3212.59 | 315.45 | 3.17 | 45.48–357.66 |
| 512 | 8792.35 | 76.60 | 13.05 | 68.24–300.11 |

## Weight precision at fixed worker count

These timings use the current optimized kernels with two workers and a 16-token prompt.
The last column comes from the [separate quality evaluation](../results/int4-study.jsonl)
on 8,184 targets. File sizes are checked against that evaluation. Model size excludes the KV
cache and working buffers. The mixed model retains INT8 for the embedding and attention
weights and uses fitted INT4 scales for MLP weights.

| Format | MiB | Decode ms/token | Perplexity |
|---|---:|---:|---:|
| FP32 | 474.7 | 26.48 | 32.62 |
| INT8 | 128.6 | 25.39 | 32.79 |
| INT4 | 69.7 | 34.50 | 838.15 |
| Fitted INT4 | 69.7 | 40.47 | 345.71 |
| INT8 attention and embedding, fitted INT4 MLP | 101.6 | 53.87 | 33.27 |

With 128 input tokens, median decode times were 25.69 ms/token for FP32,
108.99 for INT8, 55.51 for INT4 and 57.60 for
the mixed model. Greedy sequences may differ between precisions.

## Method and reproduction

The [19 configurations](../results/scaling.jsonl) run one at a time. Each process loads the
model once, warms up with one prompt, then times three further prompts consisting of repeated
GPT-2 token 15496. The engine resets the sequence between prompts. Every trial times prompt
processing separately from four greedy decode steps and excludes loading and tokenization.
Throughput is the reciprocal of the median time per token. Whiskers show the full observed
range. This is a short CPU diagnostic, with no claim of steady-state production throughput.

Follow the [main instructions](../README.md) to build the Release engine and export FP32,
INT8 and INT4 weights. Run the following from the root in the same Python environment.
The first two commands create the remaining weight exports and score one window each.

```sh
python tools/int4_study.py fit4 --count 1
python tools/int4_study.py attention8 --count 1
cmake -S . -B build-scaling-scalar -DCMAKE_BUILD_TYPE=Release -DSCALAR=ON
cmake --build build-scaling-scalar --target microinfer
nice -n 18 python tools/scaling.py
python tools/scaling_report.py
python tools/scaling_report.py --check
```

The runner saves one complete configuration per file in `scratch/scaling`. Run the same
command to resume after an interruption. For a new build or machine, choose a fresh directory
using `--folder` on both scripts. The runner uses POSIX file locking, a six-hour default time
limit and an optional ISO 8601 `--deadline`. A shared `--lock` path can serialize model loading
with another process using the same lock. On macOS, it defers launches under memory pressure.
The report script replaces the local scaling snapshot only after all configurations validate.
