"""Measure decode wall time inside each transformer stage with steady_clock."""

import json
import os
import statistics
import subprocess
from pathlib import Path


def main():
    exe = os.getenv("ENGINE", "build/microinfer")
    prompt = "464 3139 286 4881 318\n"
    out = subprocess.check_output(
        [exe, "models/32.minf", "profile", "17"],
        text=True,
        env=dict(os.environ, THREADS="2", CACHE="1", TILE="32"),
        input=prompt * 6,
    )
    rows = [json.loads(line) for line in out.splitlines()[1:]]
    assert len(rows) == 5
    totals = [sum(row.values()) for row in rows]
    idx = totals.index(statistics.median(totals))
    shares = {k: round(v / totals[idx] * 100, 2) for k, v in rows[idx].items()}
    record = dict(
        threads=2,
        decode_steps=16,
        stage_ms_per_token=rows,
        median_total_ms=totals[idx],
        median_trial_percent=shares,
    )
    Path("results/profile.json").write_text(json.dumps(record, indent=2) + "\n")
    print(record["median_total_ms"], shares)


if __name__ == "__main__":
    main()
