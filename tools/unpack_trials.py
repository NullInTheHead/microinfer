"""Compare the scalar and AArch64 unpack implementations with the same dot kernel."""

import json
import os
import statistics
import subprocess
from pathlib import Path

env = dict(os.environ, THREADS="2", CACHE="1", TILE="32")
text = "15496 " * 8 + "\n"
with Path("results/unpack.jsonl").open("w") as f:
    for bits in [4, 8]:
        traces = []
        for version, exe in [
            ("scalar", os.getenv("BASELINE", "build-unpack/microinfer")),
            ("neon", "build/microinfer"),
        ]:
            cmd = [exe, f"models/{bits}.minf"]
            traces.append(subprocess.check_output(cmd + ["trace"], env=env, input=text.encode()))
            raw = subprocess.check_output(cmd + ["bench", "5"], input=text * 6, env=env, text=True)
            times = [float(z.split()[2]) for z in raw.splitlines()[1:]]
            print(
                json.dumps(
                    dict(bits=bits, unpack=version, times=times, median=statistics.median(times))
                ),
                file=f,
                flush=True,
            )
        if traces[0] != traces[1]:
            raise ValueError(f"Inconsistent traces for {bits} bits")
