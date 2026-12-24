"""Check pilot measurements and render the separate centered INT4 follow-up."""

import argparse
import json
import math
from pathlib import Path

from centered_eval import TARGETS, describe, load
from corpus_report import SAVED, WINDOWS, summarize

PILOT = Path("results/centered-pilot.json")
FULL = Path("results/centered.json")
PAGE = Path("docs/centered.md")


def pilot_table(pilot):
    rows = pilot["measurements"]
    if len(rows) != 2:
        raise ValueError("Expected separate four-window and eight-window pilots")
    prior = [json.loads(line) for line in Path("results/int4-study.jsonl").read_text().splitlines()]
    lines = [
        "| Windows | Fitted INT4 | Centered INT4 |",
        "|---|---:|---:|",
    ]
    for row, (start, count) in zip(rows, [(0, 4), (4, 8)], strict=True):
        baseline = next(r for r in prior if r["policy"] == "fit4" and r["offset"] == start)
        value = row["perplexity"]
        if (
            row["policy"] != "fit4-centered"
            or row["offset"] != start
            or row["windows"] != count
            or row["targets"] != count * TARGETS
            or row["bytes"] != baseline["bytes"]
            or not math.isfinite(value)
            or value < 1
        ):
            raise ValueError("Unmatched centered policy measurement")
        lines.append(
            f"| {start + 1}–{start + count} | {baseline['perplexity']:.4f} | {value:.4f} |"
        )
    return "\n".join(lines)


def report(path, pilot):
    original = json.loads(SAVED.read_text())
    n, baseline = summarize(original)
    env = dict(original["environment"])
    env.pop("code", None)
    env["weight_sha256"] = pilot["weight_sha256"]
    losses = load(path, env)
    if len(losses) != WINDOWS or n != WINDOWS:
        raise ValueError("A complete evaluation is required")
    for row in pilot["measurements"]:
        i, k = row["offset"], row["windows"]
        check = math.exp(math.fsum(losses[i : i + k]) / (k * TARGETS))
        if not math.isclose(check, row["perplexity"], rel_tol=1e-6):
            raise ValueError(f"Pilot did not reproduce at offset {i}")
    value = math.exp(math.fsum(losses) / (WINDOWS * TARGETS))
    change = 100 * (value / baseline["32"] - 1)
    return f"""# Centered INT4 on GPT-2 small

**{describe(losses)}**

The 69.73 MiB centered export changes perplexity by {change:+.2f}% relative to C++ FP32.
All runs used the same token windows and CPU executable with two threads and tile size 64.

| Policy | Perplexity |
|---|---:|
| FP32 | {baseline["32"]:.4f} |
| INT8 | {baseline["8"]:.4f} |
| Mixed attention8 | {baseline["attention8"]:.4f} |
| Fitted INT4 | {baseline["fit4"]:.4f} |
| Centered INT4 | {value:.4f} |

Each 1,024-token window starts with an empty cache. Perplexity is the exponential
of total negative log likelihood divided by the total number of targets.
The 12 pilot windows are included and both pilot scores reproduced.
This follow-up reuses the test split from the [six-policy comparison](corpus.md).

See [method and commands](../INT4.md#centering-the-tied-embedding) and
[per-window losses](../results/centered.json).
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", type=Path, help="Complete checkpoint matching the pilot")
    args = parser.parse_args()
    pilot = json.loads(PILOT.read_text())
    if pilot_table(pilot) not in Path("INT4.md").read_text():
        raise ValueError("Stale pilot table")
    if args.render:
        page = report(args.render, pilot)
        FULL.write_bytes(args.render.read_bytes())
        PAGE.write_text(page)
    if (FULL.exists() or PAGE.exists()) and report(FULL, pilot) != PAGE.read_text():
        raise ValueError("Stale centered INT4 report")
