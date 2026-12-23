"""Short CPU benchmark. Exclude process startup, weight I/O and one warm-up per setting."""

import argparse
import json
import os
import platform
import statistics as st
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--repeats", type=int, default=3)
parser.add_argument("--decode", type=int, default=4)
parser.add_argument("--threads", type=int, nargs="+", default=[1, 2])
args = parser.parse_args()
folder = Path("results")
folder.mkdir(exist_ok=True)
hardware = dict(
    os=platform.system(),
    machine=platform.machine(),
    cpus=os.cpu_count(),
    compiler=subprocess.getoutput("c++ --version").splitlines()[0],
)
if platform.system() == "Darwin":
    for key in ["machdep.cpu.brand_string", "hw.memsize", "hw.l1dcachesize", "hw.l2cachesize"]:
        hardware[key] = subprocess.check_output(["sysctl", "-n", key], text=True).strip()
(folder / "hardware.json").write_text(json.dumps(hardware, indent=2) + "\n")


def bench(bits=32, threads=2, cache=True, tile=32, lengths=(8, 32)):
    weights = Path(f"models/{bits}.minf")
    env = dict(os.environ, THREADS=str(threads), CACHE=str(int(cache)), TILE=str(tile))
    payload = "".join(("15496 " * n + "\n") * (args.repeats + 1) for n in lengths)
    out = subprocess.check_output(
        ["build/microinfer", weights, "bench", str(args.decode + 1)],
        input=payload,
        text=True,
        env=env,
    )
    rows = iter(out.splitlines())
    for n in lengths:
        load = float(next(rows).split()[0])
        prefill, decode = zip(
            *[list(map(float, next(rows).split()[1:])) for _ in range(args.repeats)], strict=True
        )
        row = dict(
            bits=bits,
            bytes=weights.stat().st_size,
            threads=threads,
            cache=cache,
            tile=tile,
            length=n,
            steps=args.decode,
            load_ms=load,
            prefill_ms=prefill,
            decode_ms=decode,
            median_ms=st.median(decode),
            decode_cv=st.pstdev(decode) / st.mean(decode),
        )
        print(json.dumps(row), file=f, flush=True)
        print(bits, threads, cache, tile, n, round(st.median(decode), 2), flush=True)


with (folder / "bench.jsonl").open("w") as f:
    for threads in args.threads:
        bench(threads=threads)
    for bits in (8, 4):
        bench(bits)
    bench(cache=False)
    for tile in (1, 8, 16, 64):
        bench(tile=tile, lengths=(32,))
    bench()
