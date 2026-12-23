"""Validate the predeclared policy selection and disjoint confirmation tables."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def tables():
    experiments = {0: {}, 4: {}}
    sizes = {}
    for line in (ROOT / "results/int4-study.jsonl").read_text().splitlines():
        row = json.loads(line)
        offset, name = row["offset"], row["policy"]
        count = {0: 4, 4: 8}[offset]
        if row["windows"] != count or row["targets"] != count * 1023:
            raise ValueError(f"Unmatched evaluation windows for {name}")
        if name in experiments[offset] or sizes.setdefault(name, row["bytes"]) != row["bytes"]:
            raise ValueError(f"Duplicate measurement or mismatched size for {name}")
        value = row["perplexity"]
        if not math.isfinite(value) or value < 1 or row["bytes"] <= 0:
            raise ValueError(f"Invalid result for {name}")
        experiments[offset][name] = value

    selection, confirmation = experiments[0], experiments[4]
    if set(selection) != {"fit4", "embed8", "fit4-embed8", "attention8", "mlp-output8", "mlp8"}:
        raise ValueError("Incomplete policy comparison")
    best = min(selection, key=selection.get)
    if set(confirmation) != {"32", "8", "4", "fit4", best}:
        raise ValueError(f"Expected baselines and the selected policy {best}")
    lines = ["| Policy | MiB | First four windows | Next eight windows |", "|---|---:|---:|---:|"]
    for name in ("32", "8", "4", *sorted(selection)):
        first = f"{selection[name]:.4f}" if name in selection else "—"
        second = f"{confirmation[name]:.4f}" if name in confirmation else "—"
        lines.append(f"| {name} | {sizes[name] / 2**20:.2f} | {first} | {second} |")
    return "\n".join(lines)


if __name__ == "__main__":
    if tables() not in (ROOT / "INT4.md").read_text():
        raise SystemExit("INT4.md does not match the saved measurements")
