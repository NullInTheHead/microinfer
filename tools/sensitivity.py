"""Compare one fitted four-bit group at a time against the INT8 model."""

import argparse
import json
import math
from pathlib import Path

RES = Path("results")
PLOT = RES / "int4-sensitivity.svg"
FOLLOWUP = RES / "embedding-followup.json"
LABELS = {
    "8": "INT8 baseline",
    "attention8": "MLP only",
    "mlp8": "Attention only",
    "embed4-only": "Tied embedding only",
}


def measured():
    current = json.loads(FOLLOWUP.read_text())
    original = [json.loads(line) for line in (RES / "int4-study.jsonl").read_text().splitlines()]
    values = {}
    for row in [*current, *original]:
        name = row["policy"]
        if row["offset"] or name not in LABELS:
            continue
        if (row["windows"], row["targets"]) != (4, 4092) or name in values:
            raise ValueError(f"Unmatched sample for {name}")
        ppl = row["perplexity"]
        if not math.isfinite(ppl) or ppl < 1 or row["bytes"] <= 0:
            raise ValueError(f"Invalid measurement for {name}")
        values[name] = ppl
    if values.keys() != LABELS.keys():
        raise ValueError("Incomplete group comparison")
    return values


def chart(values):
    baseline = values["8"]
    ratios = {k: v / baseline for k, v in values.items()}
    limit = max(2, math.ceil(math.log2(max(ratios.values()))))
    floor = min(0, math.floor(math.log2(min(ratios.values()))))

    def x(ratio):
        return round(228 + 370 * (math.log2(ratio) - floor) / (limit - floor), 2)

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 371" role="img">',
        "<title>Perplexity when only one group uses fitted INT4</title>",
        '<rect width="880" height="371" rx="12" fill="#10202f"/>',
        '<g font-family="system-ui,sans-serif" fill="#f1f5f9" font-size="15">',
        '<text x="28" y="38" font-size="21" font-weight="600">Which weights need precision?</text>',
        '<text x="28" y="67" fill="#bdd1e5">First 4 WikiText-2 windows · 4,092 targets · '
        "lower perplexity is better</text>",
        '<g fill="#bdd1e5" font-size="13"><text x="28" y="107">Fitted INT4 group</text>',
        '<text x="228" y="107">Relative to INT8 · log scale</text>',
        '<text x="727" y="107" text-anchor="end">Perplexity</text>',
        '<text x="845" y="107" text-anchor="end">Change</text></g>',
    ]
    for step in range(floor, limit + 1):
        px = x(2**step)
        parts.extend(
            [
                f'<path d="M{px} 118V294" stroke="#41566a"/>',
                f'<text x="{px}" y="317" text-anchor="middle">{2**step:g}×</text>',
            ]
        )
    for i, (key, label) in enumerate(LABELS.items()):
        y = 145 + i * 43
        color = "#f9ba78" if key == "embed4-only" else "#61dccc"
        px = x(ratios[key])
        parts.extend(
            [
                f'<text x="28" y="{y + 5}">{label}</text>',
                f'<path d="M{x(1)} {y}H{px}" stroke="{color}" stroke-width="4"/>',
                f'<circle cx="{px}" cy="{y}" r="6" fill="{color}"/>',
                f'<text x="727" y="{y + 5}" text-anchor="end">{values[key]:.4f}</text>',
                f'<text x="845" y="{y + 5}" text-anchor="end">{ratios[key] - 1:+.2%}</text>',
            ]
        )
    parts.extend(
        [
            '<text x="28" y="351" fill="#bdd1e5" font-size="13">'
            "Other quantized groups stay at INT8. Position embeddings and biases stay at FP32."
            "</text></g></svg>",
            "",
        ]
    )
    return "\n".join(parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    plot = chart(measured())
    if args.check:
        if PLOT.read_text() != plot:
            raise SystemExit("Sensitivity figure differs from the saved rows")
    else:
        PLOT.write_text(plot)
