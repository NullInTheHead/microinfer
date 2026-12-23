"""Plot an optimistic, weight-only traffic model for the measured two-thread trials."""

import json
import os
import statistics
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

folder = Path("results")


def run_trials():
    text = ("15496 " * 32 + "\n") * 4
    for bits in (32, 8, 4):
        output = subprocess.check_output(
            ["build/microinfer", f"models/{bits}.minf", "bench", "5"],
            input=text,
            text=True,
            env=dict(os.environ, THREADS="2", CACHE="1", TILE="32"),
        )
        values = [list(map(float, line.split())) for line in output.splitlines()[1:]]
        yield dict(bits=bits, prefill_ms=[v[1] for v in values], decode_ms=[v[2] for v in values])


trials = list(run_trials())
ceilings = {}
for n in [1, 2]:
    _, bandwidth, peak = subprocess.check_output(["build/ceilings", str(n)], text=True).split()
    ceilings[n] = dict(GB_s=float(bandwidth), GFLOP_s=float(peak))
bandwidth, peak = ceilings[2]["GB_s"], ceilings[2]["GFLOP_s"]
x = np.logspace(-1.2, 2, 150)
fig, ax = plt.subplots(figsize=(8.5, 5), layout="constrained")
ax.loglog(
    x, np.minimum(bandwidth * x, peak), color="#156169", lw=3, label="Empirical two-thread roof"
)
ax.set_xlabel("Ideal arithmetic intensity   ·   FLOP per byte")
ax.set_ylabel("Effective GFLOP/s")
ax.set_title("GPT-2 small   /   two-thread projections on M3", loc="left")
ax.grid(which="major", color="#e0e7ec")
ax.spines[["top", "right"]].set_visible(False)
points = {}
for row in trials:
    bits = row["bits"]
    for mode in ["decode", "prefill"] if bits == 32 else ["decode"]:
        label = ("FP" if bits == 32 else "INT") + str(bits) + " " + mode
        if label in points:
            continue
        tokens = 32 if mode == "prefill" else 1
        # Each block has four projections with 12*d*d weights in total.
        # Prefill projects only the final position to the vocabulary.
        weights = 12 * 12 * 768**2
        head = 50257 * 768
        flops = 2 * (weights * tokens + head)
        traffic = (weights + head) * {32: 4, 8: 34 / 32, 4: 18 / 32}[bits]
        seconds = statistics.median(row[mode + "_ms"]) / 1e3
        intensity = flops / traffic
        effective = flops / seconds / 1e9
        points[label] = dict(
            FLOP_B=intensity,
            GFLOP_s=effective,
            ideal_bandwidth_fraction=traffic / seconds / 1e9 / bandwidth,
        )
        ax.scatter(intensity, effective, s=55)
        ax.annotate(
            label,
            (intensity, effective),
            xytext=(6, 8 if bits != 4 else -15),
            textcoords="offset points",
        )
ax.legend(frameon=False)
ax.set_xlim(right=200)
ax.set_ylim(bottom=min(d["GFLOP_s"] for d in points.values()) / 2)
fig.savefig(folder / "roofline.png", dpi=160)
(folder / "roofline.json").write_text(
    json.dumps(dict(ceilings=ceilings, points=points, trials=trials), indent=2) + "\n"
)
