"""Matched short greedy-generation trials on the same token IDs."""

import json
import os
import statistics
import subprocess
from pathlib import Path

ids = [464, 3139, 286, 4881, 318]  # The capital of France is
prompt = " ".join(map(str, ids)) + "\n"
trials, count, threads = 5, 17, 2
env = dict(os.environ, THREADS=str(threads), TILE="32", CACHE="1")
with Path("results/llama.jsonl").open("w") as f:
    for bits in [32, 8]:
        micro = ["build/microinfer", f"models/{bits}.minf"]
        ours = subprocess.check_output(
            micro + ["generate", str(count)], input=prompt, env=env, text=True
        )
        runs = [
            ("microinfer", micro + ["bench", str(count)]),
            (
                "llama.cpp",
                ["scratch/llama_driver", f"scratch/{bits}.gguf", str(count), str(threads)],
            ),
        ]
        for engine, cmd in runs:
            output = subprocess.check_output(cmd, input=prompt * (trials + 1), text=True, env=env)
            lines = [line.split() for line in output.splitlines()[1:]]
            assert len(lines) == trials
            if engine == "microinfer":
                tokens = list(map(int, ours.split()))
                timings = [line[1:] for line in lines]
            else:
                tokens = list(map(int, lines[0][2:]))
                timings = [line[:2] for line in lines]
            prefill, decode = zip(*[list(map(float, z)) for z in timings], strict=True)
            row = dict(
                engine=engine,
                bits=bits,
                threads=threads,
                prompt=ids,
                generated=tokens,
                prefill_ms=prefill,
                decode_ms=decode,
                median_ms=statistics.median(decode),
            )
            print(json.dumps(row), file=f, flush=True)
            print(engine, bits, row["median_ms"], tokens, flush=True)
