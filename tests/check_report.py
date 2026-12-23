"""Verify the published baseline tables against saved trials without loading GPT-2."""

import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def records(name):
    return [json.loads(line) for line in (RESULTS / f"{name}.jsonl").read_text().splitlines()]


def timings(row):
    value = median(row["decode_ms"])
    # CLI output rounds the individual trials and the median independently.
    if not math.isclose(value, row["median_ms"], rel_tol=1e-5):
        raise ValueError(f"Incorrect median for {row}")
    return f"{value:.2f}"


def expected_rows():
    prompts = json.loads((RESULTS / "parity.json").read_text())
    if len(prompts) != 8 or not all(row["greedy_match"] for row in prompts):
        raise ValueError("The eight-prompt greedy agreement claim needs updating")
    logit = max(row["logits_max_abs"] for row in prompts)
    hidden = max(max(row["hidden_max_abs"]) for row in prompts)
    yield "Worst final-position logit difference", f"{logit:.8f}"
    yield "Worst intermediate absolute difference", f"{hidden:.6f}"

    trials = records("bench")
    quality = {row["model"]: row for row in records("ppl")}
    if {row["targets"] for row in quality.values()} != {1023}:
        raise ValueError("The sample table requires the same 1,023 targets for every model")
    yield "PyTorch FP32", "—", f"{quality['torch']['perplexity']:.4f}", "—"

    def trial(bits, length=32, threads=2, cache=True, index=0):
        matches = [
            row
            for row in trials
            if row["bits"] == bits
            and row["length"] == length
            and row["tile"] == 32
            and row["threads"] == threads
            and row["cache"] == cache
        ]
        return matches[index]

    for bits, label in [(32, "C++ FP32"), (8, "C++ INT8"), (4, "C++ INT4")]:
        row = trial(bits)
        size = row["bytes"] / 2**20
        yield label, f"{size:.1f}", f"{quality[str(bits)]['perplexity']:.4f}", timings(row)

    for label, options in [
        ("Two threads, recompute", {"cache": False}),
        ("One thread, cache", {"threads": 1}),
        ("Two threads, cache", {}),
        ("Two threads, cache, final repeat", {"index": 1}),
    ]:
        yield label, timings(trial(32, 8, **options)), timings(trial(32, 32, **options))

    comparison = records("llama")
    if len({tuple(row["prompt"]) for row in comparison}) != 1:
        raise ValueError("Mismatched comparison prompts")
    for engine, label in [("microinfer", "MicroInfer"), ("llama.cpp", "llama.cpp")]:
        for bits in [32, 8]:
            (row,) = [r for r in comparison if r["engine"] == engine and r["bits"] == bits]
            precision = (
                "FP32" if bits == 32 else {"microinfer": "INT8", "llama.cpp": "Q8_0"}[engine]
            )
            yield label, precision, f"{median(row['prefill_ms']):.2f}", timings(row)

    roof = json.loads((RESULTS / "roofline.json").read_text())
    for key, name in [("1", "One"), ("2", "Two")]:
        ceiling = roof["ceilings"][key]
        yield name, f"{ceiling['GB_s']:.2f}", f"{ceiling['GFLOP_s']:.2f}"
    for case, point in roof["points"].items():
        traffic = point["ideal_bandwidth_fraction"]
        yield case, f"{point['FLOP_B']:.2f}", f"{point['GFLOP_s']:.2f}", f"{traffic:.1%}"

    unpack = {(r["bits"], r["unpack"]): median(r["times"]) for r in records("unpack")}
    for bits in (8, 4):
        scalar, neon = unpack[bits, "scalar"], unpack[bits, "neon"]
        yield f"INT{bits}", f"{scalar:.2f}", f"{neon:.2f}", f"{scalar / neon:.2f}×"


def check(report):
    rows = {
        tuple(cell.strip() for cell in line.strip("|").split("|"))
        for line in report.splitlines()
        if line.startswith("|")
    }
    expected = set(expected_rows())
    missing = sorted(expected - rows)
    if missing:
        raise ValueError(f"Missing or stale REPORT.md rows: {missing}")
    print(f"Verified {len(expected)} rows against the recorded measurements.")


if __name__ == "__main__":
    check((ROOT / "REPORT.md").read_text())
