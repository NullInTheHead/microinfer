"""Keep the project summary aligned with complete corpus measurements."""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from corpus_report import POLICIES, WINDOWS, summarize

ROOT = Path(__file__).resolve().parents[1]


def summary():
    n, scores = summarize(json.loads((ROOT / "results/corpus.json").read_text()))
    if n != WINDOWS:
        raise ValueError("The headline requires all complete WikiText-2 windows")
    sizes = {}
    for line in (ROOT / "results/int4-study.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["offset"] == 4:
            sizes[row["policy"]] = row["bytes"] / 2**20
    centered = json.loads((ROOT / "results/centered.json").read_text())
    pilot = json.loads((ROOT / "results/centered-pilot.json").read_text())
    if len(centered["window_nll"]) != n:
        raise ValueError("Centered INT4 requires all complete windows")
    sizes["centered"] = pilot["measurements"][0]["bytes"] / 2**20
    scores["centered"] = math.exp(math.fsum(centered["window_nll"]) / (n * 1023))
    labels = {**POLICIES, "centered": "Centered INT4"}
    lines = [
        f"**{n} complete windows · {n * 1023:,} next-token targets per configuration**",
        "",
        "| Implementation | File size (MiB) | Perplexity |",
        "|---|---:|---:|",
    ]
    for key in ("torch", "32", "8", "attention8", "centered", "fit4", "4"):
        size = "—" if key == "torch" else f"{sizes[key]:.2f}"
        lines.append(f"| {labels[key]} | {size} | {scores[key]:.4f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    for filename in ("README.md", "REPORT.md", "INT4.md"):
        if summary() not in (ROOT / filename).read_text():
            raise SystemExit(f"Stale benchmark headline in {filename}")
    print("All three summaries match the seven full-window measurements.")
