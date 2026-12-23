"""Aggregate matched eight-window blocks of WikiText-2 without loading the model."""

import argparse
import json
import math
import re
from pathlib import Path

POLICIES = {
    "torch": "PyTorch FP32",
    "32": "C++ FP32",
    "8": "INT8",
    "4": "Original INT4",
    "fit4": "Fitted INT4",
    "attention8": "Mixed attention8",
}
WINDOWS = 280
BLOCK = 8
EXPECTED = "17dea61b813e6b0f03f06b7e7e10a68b9ecc129da484a7163f30a97f275ee81b"
SAVED = Path("results/corpus.json")
PAGE = Path("docs/corpus.md")


def collect(root, limit):
    """Take the same complete prefix for every policy, even during a live run."""
    rows = []
    for start in range(0, limit, BLOCK):
        files = [root / f"{model}-{start:03}.json" for model in POLICIES]
        if not all(file.is_file() for file in files):
            break
        rows.extend(json.loads(file.read_text()) for file in files)
    return {"environment": json.loads((root / "environment.json").read_text()), "blocks": rows}


def summarize(data):
    env = data["environment"]
    if env["inputs"] != EXPECTED or (env["threads"], env["tile"]) != (2, 64):
        raise ValueError("Unexpected evaluation data or settings")
    if not re.fullmatch("[0-9a-f]{64}", env["binary"]):
        raise ValueError("Invalid binary fingerprint")
    rows = data["blocks"]
    n = len(rows) // len(POLICIES) * BLOCK
    expected = [(model, i) for i in range(0, n, BLOCK) for model in POLICIES]
    if not 0 < n <= WINDOWS or [(r["model"], r["start"]) for r in rows] != expected:
        raise ValueError("Require a nonempty aligned prefix for every model")
    scores = {}
    for model in POLICIES:
        blocks = [row for row in rows if row["model"] == model]
        versions = {row["weight_sha256"] for row in blocks}
        if len(versions) != 1 or not re.fullmatch("[0-9a-f]{64}", versions.pop()):
            raise ValueError("Inconsistent weight fingerprint")
        for row in blocks:
            if (row["windows"], row["targets"]) != (BLOCK, 1023 * BLOCK):
                raise ValueError("Incorrect target count")
            if not math.isfinite(row["nll"]) or row["nll"] <= 0:
                raise ValueError("Invalid loss")
        scores[model] = math.exp(math.fsum(r["nll"] for r in blocks) / (1023 * n))
    return n, scores


def report(data):
    n, values = summarize(data)
    coverage = "All complete windows" if n == WINDOWS else "Partial prefix"
    lines = [
        "# WikiText-2 quality across matched windows",
        "",
        f"**{coverage}** · {n}/{WINDOWS} windows · {n * 1023:,} next-token targets per policy.",
        "",
        "| Model | Perplexity | Ratio to C++ FP32 |",
        "|---|---:|---:|",
        *(
            f"| {name} | {values[k]:.4f} | {values[k] / values['32']:.5f} |"
            for k, name in POLICIES.items()
        ),
        "",
        "Lower perplexity is better. Each row uses the same contiguous prefix of complete, "
        "non-overlapping 1,024-token windows from the WikiText-2 raw test split. The engine "
        "resets between windows. Each window contributes 1,023 targets. The short trailing "
        "fragment and transitions across boundaries are excluded.",
        "",
        "For every eight windows the runner records the sum of negative log likelihoods. "
        "The table exponentiates the total loss divided by the total number of scored tokens. "
        "Mixed attention8 keeps embeddings and attention projections at eight bits. "
        "The fitted and mixed policies were explored on early windows that are included here. "
        "Use the separate [confirmation experiment](../INT4.md) for a disjoint comparison.",
        "",
        "Run `THREADS=2 TILE=64 python tools/ppl.py --windows "
        + str(n)
        + " --models torch 32 8 4 fit4 attention8` with the exported weights. "
        "Use `python tools/corpus_report.py --check` to verify the table offline.",
        "",
        "[Recorded losses and model fingerprints](../results/corpus.json)",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--from-blocks", type=Path)
    parser.add_argument("--windows", type=int, default=WINDOWS)
    args = parser.parse_args()
    if args.check:
        if report(json.loads(SAVED.read_text())) != PAGE.read_text():
            raise ValueError("Published table differs from block losses")
    else:
        if not 0 < args.windows <= WINDOWS or args.windows % BLOCK:
            parser.error("Choose a multiple of eight between 8 and 280")
        records = collect(args.from_blocks, args.windows)
        table = report(records)
        if summarize(records)[0] != args.windows:
            raise ValueError("The requested prefix is incomplete")
        SAVED.write_text(json.dumps(records, indent=2) + "\n")
        PAGE.write_text(table)
