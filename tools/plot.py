"""Draw timing comparisons from the first trial group for each setting."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = Path("results")
trials = {}
for row in map(json.loads, (out / "bench.jsonl").read_text().splitlines()):
    key = tuple(row[k] for k in ("bits", "threads", "cache", "tile", "length"))
    trials.setdefault(key, row)

fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
for ax in axes.flat:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e0e7ec")
    ax.set_ylim(bottom=0)


def series(ax, labels, keys, colour, metric="decode_ms", name=None):
    q1, mid, q3 = np.percentile([trials[k][metric] for k in keys], [25, 50, 75], axis=1)
    ax.errorbar(
        labels,
        mid,
        yerr=[mid - q1, q3 - mid],
        fmt="o-" if name else "o",
        lw=2,
        markersize=7,
        capsize=6,
        color=colour,
        label=name,
    )
    ax.set_ylim(0, max(ax.get_ylim()[1], q3.max() * 1.14))


navy, orange = "#15516c", "#c95031"
ax = axes[0, 0]
for enabled, colour in [(False, orange), (True, navy)]:
    series(
        ax,
        ["8 tokens", "32 tokens"],
        [(32, 2, enabled, 32, n) for n in (8, 32)],
        colour,
        name="KV cache" if enabled else "Recompute",
    )
ax.set_title("Prefix length  /  ms per token")
ax.legend(frameon=False)
series(axes[0, 1], ["FP32", "INT8", "INT4"], [(b, 2, True, 32, 32) for b in (32, 8, 4)], navy)
axes[0, 1].set_title("Weight precision  /  ms per token")
series(axes[1, 0], ["1 thread", "2 threads"], [(32, n, True, 32, 32) for n in (1, 2)], navy)
axes[1, 0].set_title("Parallelism  /  ms per token")
tiles = [1, 8, 16, 32, 64]
series(axes[1, 1], list(map(str, tiles)), [(32, 2, True, n, 32) for n in tiles], navy, "prefill_ms")
axes[1, 1].set_title("Prompt tile size  /  prefill ms")
hardware = json.loads((out / "hardware.json").read_text())
l1_kib = int(hardware["hw.l1dcachesize"]) // 1024
l2_kib = int(hardware["hw.l2cachesize"]) // 1024
# One input row contains 768 single-precision activations. No tile can
# contain more than the 32 positions present in this prompt.
panel_kib = [min(tile, 32) * 768 * 4 // 1024 for tile in tiles]
labels = [f"{tile}\n{size} KiB" for tile, size in zip(tiles, panel_kib, strict=True)]
axes[1, 1].set_xticks(range(len(tiles)), labels)
axes[1, 1].set_xlabel(
    f"Input panel only   •   L1D {l1_kib} KiB   •   L2 {l2_kib / 1024:g} MiB",
    color=navy,
)
fig.suptitle("GPT-2 small on Apple M3    •    Median and interquartile range", fontsize=15)
fig.savefig(out / "cpu.png", dpi=160)
