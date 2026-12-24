"""Render the paired GPT-2 comparison from complete replay trials."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

from sweep import ENGINES, FORMATS, INPUTS, LLAMA, plan, sha, validate

SAVED = Path("results/matched.json")
PAGE = Path("docs/matched.md")
LABELS = {"microinfer": "MicroInfer", "llama": "llama.cpp"}
BOOKENDS = ("opening", "closing")


def check(data):
    env = data["environment"]
    if env["llama"] != LLAMA or env["inputs"] != INPUTS:
        raise ValueError("Unexpected engine or input sequence")
    if not re.fullmatch("[0-9a-f]{40}", env["microinfer"]):
        raise ValueError("Missing MicroInfer commit")
    if env["verified"] != {"Q4_0": 123532032, "Q8_0": 123532032}:
        raise ValueError("Incomplete quantized weight verification")
    hashes = env["sha256"]
    if len(hashes) != 10 or not all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes.values()):
        raise ValueError("Invalid artifact fingerprints")
    if hashes["compare/replay.cpp"] != sha(Path("compare/replay.cpp")):
        raise ValueError("Replay source has changed")
    cells = data["cells"]
    if list(cells) != list(plan()):
        raise ValueError("Expected all engine, precision and workload pairs in run order")
    for name, result in cells.items():
        validate(name, result)
    values = [perplexity(cells, "F32", e) for e in ENGINES]
    if abs(values[0] / values[1] - 1) > 0.01:
        raise ValueError("Investigate FP32 discrepancy before publishing")


def perplexity(cells, kind, engine):
    row = cells[f"loss-{kind}-{engine}"]
    return math.exp(row["nll"] / row["targets"])


def trials(cells, kind, engine, cases):
    return [t for case in cases for t in cells[f"{case}-{kind}-{engine}"]["trials"]]


def rate(rows, field="decode_ms"):
    return 128000 / median(t[field] for t in rows)


def summary(cells):
    lines = [
        "| Format | Engine | Prefill tok/s | Decode tok/s | Warm TTFT ms | Peak MiB |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for kind in FORMATS:
        for engine in ENGINES:
            rows = trials(cells, kind, engine, BOOKENDS)
            ttft = median(t["ttft_ms"] for t in rows)
            peak = max(t["peak_kib"] for t in rows) / 1024
            lines.append(
                f"| {kind} | {LABELS[engine]} | {rate(rows, 'prefill_ms'):.1f} | "
                f"{rate(rows):.1f} | {ttft:.2f} | {peak:.1f} |"
            )
    return "\n".join(lines)


def scaling(cells):
    groups = [("single",), ("short",), BOOKENDS, ("long",), ("opening",), ("closing",)]
    lines = [
        "| Format | Engine | 1 thread, 128 | 2 threads, 16 | 2 threads, 128 | "
        "2 threads, 512 | 128 opening | 128 closing |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for kind in FORMATS:
        for e in ENGINES:
            speeds = [rate(trials(cells, kind, e, cases)) for cases in groups]
            lines.append(
                f"| {kind} | {LABELS[e]} | " + " | ".join(f"{v:.1f}" for v in speeds) + " |"
            )
    return "\n".join(lines)


def prefill(cells):
    groups = [(128, ("single",)), (16, ("short",)), (128, BOOKENDS), (512, ("long",))]
    lines = [
        "| Format | Engine | 1 thread, 128 | 2 threads, 16 | 2 threads, 128 | 2 threads, 512 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for kind in FORMATS:
        for e in ENGINES:
            entries = []
            for length, cases in groups:
                rows = trials(cells, kind, e, cases)
                speed = 1000 * length / median(r["prefill_ms"] for r in rows)
                ttft = median(r["ttft_ms"] for r in rows)
                entries.append(f"{speed:.1f} / {ttft:.1f}")
            lines.append(f"| {kind} | {LABELS[e]} | " + " | ".join(entries) + " |")
    return "\n".join(lines)


def quality(cells):
    lines = [
        "| Engine | F32 | Q8_0 | Q8_0 change | Q4_0 | Q4_0 change |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for e in ENGINES:
        fp, q8, q4 = (perplexity(cells, k, e) for k in FORMATS)
        lines.append(
            f"| {LABELS[e]} | {fp:.4f} | {q8:.4f} | {100 * (q8 / fp - 1):+.2f}% | "
            f"{q4:.4f} | {100 * (q4 / fp - 1):+.2f}% |"
        )
    return "\n".join(lines)


def report(data):
    check(data)
    env = data["environment"]
    cells = data["cells"]
    us, them = (rate(trials(cells, "Q4_0", e, BOOKENDS)) for e in ENGINES)
    rev = env["microinfer"]
    return f"""# GPT-2 replay on two CPU engines

At 128 prompt tokens and 128 decode steps, MicroInfer delivered **{us:.1f} tokens/s**
with Q4_0. llama.cpp delivered **{them:.1f} tokens/s** using the same weights.
The ratio of llama.cpp to MicroInfer throughput was {them / us:.2f}× on this run.

## Two threads, 128 prompt tokens and 128 decode steps

{summary(cells)}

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

{scaling(cells)}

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

{prefill(cells)}

## Next-token loss on one matched window

{quality(cells)}

Perplexity is exp(total negative log likelihood / 1,023). Percent changes use
each engine’s own full-precision baseline. All 1,024 input IDs are identical
and the KV cache starts empty. These results isolate this comparison on one
window. The [280-window study](corpus.md) evaluates different quantizers.

## What is matched

- [MicroInfer {rev[:7]}](https://github.com/NullInTheHead/microinfer/tree/{rev})
  and [llama.cpp {LLAMA[:7]}](https://github.com/ggml-org/llama.cpp/tree/{LLAMA}).
  The [replay driver](../compare/replay.cpp) is shared by both executables.
- {env["platform"]}. {env["compiler"]}.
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
[CPU dispatch table](https://github.com/ggml-org/llama.cpp/blob/{LLAMA}/ggml/src/ggml-cpu/ggml-cpu.c#L268-L308)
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
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--input", type=Path, default=Path("scratch/matched/sweep.json"))
    args = parser.parse_args()
    path = SAVED if args.check else args.input
    text = report(json.loads(path.read_text()))
    if args.check:
        if PAGE.read_text() != text:
            raise ValueError("The comparison report differs from its trial records")
    else:
        print(text, end="")
