"""Audit per-prompt parity traces and the accompanying comparison table."""

import json
import math
from pathlib import Path


def summarize(path):
    rows = json.loads(Path(path).read_text())
    assert [r["length"] for r in rows] == [1, 5, 11, 61, 10, 4, 8, 209]
    for row in rows:
        errors = row["hidden_max_abs"]
        assert len(errors) == 13 and errors[0] == 0.0
        assert all(math.isfinite(e) and e >= 0 for e in errors)
        assert row["hidden_target_met"] is (max(errors) <= 0.001)
        assert row["greedy_match"] is True
        assert 0 <= row["logits_max_abs"] <= 0.01
    return (
        sum(r["hidden_target_met"] for r in rows),
        max(max(r["hidden_max_abs"]) for r in rows),
        max(r["logits_max_abs"] for r in rows),
    )


paths = ("results/parity.json", "docs/ordered-fp32.json", "docs/arm-fp32.json")
counts, hidden, logits = zip(*(summarize(p) for p in paths), strict=True)
assert counts[-1] == 8
report = Path("docs/fp32-parity.md").read_text().splitlines()
for label, values in (
    ("Prompts meeting the hidden-state target", [f"{n}/8" for n in counts]),
    ("Largest absolute hidden-state error", [f"{n:.6f}" for n in hidden]),
    ("Largest absolute final-position logit error", [f"{n:.6f}" for n in logits]),
):
    row = "| " + " | ".join([label, *values]) + " |"
    assert row in report, f"Expected {row}"
