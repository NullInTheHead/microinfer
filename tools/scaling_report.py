"""Publish a complete scaling run and check the rendered tables against raw trials."""

import argparse
import json
from pathlib import Path
from statistics import median

from scaling import plan, validate

RAW = Path("results/scaling.jsonl")
DOC = Path("docs/scaling.md")
PLOT = Path("results/scaling.svg")

THREADS = ["neon", "reference", "threads4", "threads8"]
CONTEXT = ["reference", "context64", "context128", "context256", "context512"]
LADDER = {
    "recompute": "Full-prefix recomputation",
    "cache": "Reuse keys and values",
    "blocked": "Process up to 32 prompt positions per weight row",
    "neon": "Use the NEON dot product",
    "reference": "Use two workers",
}
PRECISION = {
    "reference": "FP32",
    "int8": "INT8",
    "int4": "INT4",
    "fitted": "Fitted INT4",
    "mixed": "INT8 attention and embedding, fitted INT4 MLP",
}


def measured(raw):
    rows = [json.loads(line) for line in raw.splitlines()]
    data = {}
    for case, row in zip(plan(), rows, strict=True):
        validate(row, case)
        if row["machine"] != rows[0]["machine"]:
            raise ValueError("Mixed CPU architectures")
        data[case.name] = row
    return data


def chart(data):
    """Two independent panels on zero-based axes. Whiskers show the trial range."""
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 340">',
        "<title>Median milliseconds per decoded token, with minimum and maximum</title>",
        '<rect width="900" height="340" fill="#f5f8fa"/>',
        '<g font-family="system-ui,sans-serif" fill="#152f43">',
    ]
    for start, keys, label, feature, color in [
        (34, THREADS, "Worker count", "workers", "#146b80"),
        (478, CONTEXT, "Prompt tokens", "tokens", "#66408a"),
    ]:
        ceiling = max(max(data[k]["decode_ms"]) for k in keys) * 1.18
        parts.append(f'<text x="{start}" y="33" font-size="19" font-weight="600">{label}</text>')
        for n in range(5):
            y = 257 - n * 49
            parts.append(
                f'<path d="M{start + 45} {y} h335" stroke="#d2dee5"/>'
                f'<text x="{start + 36}" y="{y + 4}" text-anchor="end" font-size="12">'
                f"{ceiling * n / 4:.1f}</text>"
            )
        for i, key in enumerate(keys):
            row = data[key]
            x = start + 45 + 335 * (i + 0.5) / len(keys)
            a, b, c = [257 - v * 196 / ceiling for v in sorted(row["decode_ms"])]
            caption = row["case"][feature]
            parts.append(
                f'<rect x="{x - 16}" y="{b}" width="32" height="{257 - b}" fill="{color}"/>'
                f'<path d="M{x} {a} V{c} M{x - 5} {a} h10 M{x - 5} {c} h10" '
                f'stroke="#102533" stroke-width="2"/>'
                f'<text x="{x}" y="{c - 9}" text-anchor="middle" font-size="13">'
                f"{median(row['decode_ms']):.1f}</text>"
                f'<text x="{x}" y="280" text-anchor="middle" font-size="14">{caption}</text>'
            )
    parts.append(
        '<text x="450" y="319" text-anchor="middle" font-size="14">'
        "Median ms/token · Whiskers span three trials · Lower is faster</text></g></svg>"
    )
    return "\n".join(parts) + "\n"


def report(data):
    def pre(name):
        return median(data[name]["prefill_ms"])

    def dec(name):
        return median(data[name]["decode_ms"])

    def table(names, field):
        lines = [
            "| Setting | Prefill ms | Decode ms/token | Decode tokens/s | Min–max ms/token |",
            "|---|---:|---:|---:|---:|",
        ]
        for key in names:
            values = data[key]["decode_ms"]
            setting = data[key]["case"][field]
            lines.append(
                f"| {setting} | {pre(key):.2f} | {dec(key):.2f} | {1000 / dec(key):.2f} "
                f"| {min(values):.2f}–{max(values):.2f} |"
            )
        return "\n".join(lines)

    quality = {}
    for line in Path("results/int4-study.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["offset"] == 4 and row["targets"] == 8184:
            quality[row["policy"]] = row

    cache_trials = data["cache"]["prefill_ms"]
    blocked_trials = data["blocked"]["prefill_ms"]
    overlap = max(min(cache_trials), min(blocked_trials)) <= min(
        max(cache_trials), max(blocked_trials)
    )
    tile_observation = (
        "The scalar prefill ranges overlap, so these trials do not establish a clear tile effect."
        if overlap
        else "The scalar prefill ranges are separate on this short prompt."
    )
    ladder = []
    previous = None
    for key, label in LADDER.items():
        factor = f"{dec(previous) / dec(key):.2f}×" if previous else "—"
        ladder.append(f"| {label} | {pre(key):.2f} | {dec(key):.2f} | {factor} |")
        previous = key
    formats = []
    for key, label in PRECISION.items():
        row = data[key]
        score = quality[row["case"]["model"]]
        if row["bytes"] != score["bytes"]:
            raise ValueError(f"File size differs from quality study for {key}")
        formats.append(
            f"| {label} | {row['bytes'] / 2**20:.1f} | {dec(key):.2f} | {score['perplexity']:.2f} |"
        )

    quickest = min(THREADS, key=dec)
    fastest = data[quickest]["case"]["workers"]
    unit = "worker" if fastest == 1 else "workers"
    drift = 100 * (dec("repeat") / dec("reference") - 1)
    return f"""# CPU scaling and component comparisons

On this Apple M3 run the lowest median FP32 decode latency was **{dec(quickest):.2f} ms/token**
with **{fastest} {unit}** for a 16-token prompt. Repeating the two-worker control at the end
changed its median from {dec("reference"):.2f} to {dec("repeat"):.2f} ms/token ({drift:+.1f}%).
Treat small differences cautiously. This shared 8 GB laptop was running other work.

![CPU scaling with trial ranges](../results/scaling.svg)

## Which changes help?

Each row keeps the preceding change. The initial run uses one worker, one prompt position per
tile and no explicit vector intrinsics. The next row enables cache reuse. The ratio is the
previous row's decode time divided by the current row's time. A value above one means faster
decoding. All five rows use FP32 and a 16-token prompt.

| Change | Prefill ms | Decode ms/token | Relative to previous |
|---|---:|---:|---:|
{chr(10).join(ladder)}

With cached single-token decode, a larger prompt tile can reuse weights during prefill but
cannot reuse them across future tokens. The prefill ratio for the tile change was
{pre("cache") / pre("blocked"):.2f}×. The cache ratio was {dec("recompute") / dec("cache"):.2f}×
for decode. The scalar build disables explicit NEON. Compiler optimizations remain enabled.
{tile_observation}

## Workers at fixed prompt length

All rows use the optimized FP32 binary, a 32-position tile and a 16-token prompt.
The caller counts as a worker.

{table(THREADS, "workers")}

## Prompt length at fixed worker count

Two workers process a longer prefix while keeping the four measured decode steps fixed.
Prefill includes the initial vocabulary projection. Decode still reads the cached prefix.

{table(CONTEXT, "tokens")}

## Weight precision at fixed worker count

These timings use the current optimized kernels with two workers and a 16-token prompt.
The last column comes from the [separate quality evaluation](../results/int4-study.jsonl)
on 8,184 targets. File sizes are checked against that evaluation. Model size excludes the KV
cache and working buffers. The mixed model retains INT8 for the embedding and attention
weights and uses fitted INT4 scales for MLP weights.

| Format | MiB | Decode ms/token | Perplexity |
|---|---:|---:|---:|
{chr(10).join(formats)}

With 128 input tokens, median decode times were {dec("context128"):.2f} ms/token for FP32,
{dec("int8long"):.2f} for INT8, {dec("int4long"):.2f} for INT4 and {dec("mixedlong"):.2f} for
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
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path("scratch/scaling"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        raw = RAW.read_text()
    else:
        raw = "".join((args.folder / f"{c.name}.json").read_text() for c in plan())
    data = measured(raw)
    for path, contents in [(RAW, raw), (DOC, report(data)), (PLOT, chart(data))]:
        if args.check:
            if path.read_text() != contents:
                raise ValueError(f"Stale scaling artifact: {path}")
        else:
            path.write_text(contents)
    print(f"Validated {len(data)} scaling configurations")


if __name__ == "__main__":
    main()
