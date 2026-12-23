"""Run a resumable, serial ablation on the current CPU inference binaries."""

import argparse
import fcntl
import json
import math
import os
import platform
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class Case:
    name: str
    model: str = "32"
    tokens: int = 16
    workers: int = 2
    cache: bool = True
    tile: int = 32
    scalar: bool = False


def plan():
    """Use one common configuration across thread, context and format comparisons."""
    return [
        Case("int8", "8"),
        Case("int4", "4"),
        Case("fitted", "fit4"),
        Case("mixed", "attention8"),
        Case("reference"),
        Case("neon", workers=1),
        Case("blocked", workers=1, scalar=True),
        Case("cache", workers=1, tile=1, scalar=True),
        Case("recompute", workers=1, cache=False, tile=1, scalar=True),
        Case("threads4", workers=4),
        Case("threads8", workers=8),
        Case("context64", tokens=64),
        Case("context128", tokens=128),
        Case("context256", tokens=256),
        Case("context512", tokens=512),
        Case("int8long", model="8", tokens=128),
        Case("int4long", model="4", tokens=128),
        Case("mixedlong", model="attention8", tokens=128),
        Case("repeat"),
    ]


TRIALS = 3
STEPS = 4
TOKEN = 15496


def validate(row, case):
    if row["case"] != asdict(case):
        raise ValueError(f"{case.name}: configuration changed")
    if row["steps"] != STEPS or row["prompt_id"] != TOKEN or row["bytes"] <= 0:
        raise ValueError(f"{case.name}: invalid run metadata")
    for key in ["prefill_ms", "decode_ms"]:
        values = row[key]
        if len(values) != TRIALS or any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError(f"{case.name}: invalid {key}")


def run(case, timeout):
    weights = Path("models") / f"{case.model}.minf"
    binary = "build-scaling-scalar/microinfer" if case.scalar else "build/microinfer"
    env = dict(
        os.environ, THREADS=str(case.workers), CACHE=str(int(case.cache)), TILE=str(case.tile)
    )
    prompt = " ".join([str(TOKEN)] * case.tokens) + "\n"
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    out = subprocess.check_output(
        [binary, weights, "bench", str(STEPS + 1)],
        env=env,
        text=True,
        input=prompt * (TRIALS + 1),
        timeout=timeout,
    )
    samples = [list(map(float, line.split())) for line in out.splitlines()]
    if len(samples) != TRIALS + 1 or any(len(values) != 3 for values in samples):
        raise ValueError("Unexpected benchmark output")
    row = {
        "case": asdict(case),
        "machine": platform.machine(),
        "started": started,
        "steps": STEPS,
        "prompt_id": TOKEN,
        "bytes": weights.stat().st_size,
        "prefill_ms": [trial[1] for trial in samples[1:]],
        "decode_ms": [trial[2] for trial in samples[1:]],
    }
    validate(row, case)
    return row


def memory_ready(case):
    """Avoid starting a new model load during critical memory pressure on macOS."""
    if platform.system() != "Darwin":
        return True
    pressure = int(subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]))
    report = subprocess.check_output(["memory_pressure", "-Q"], text=True)
    free = int(report.strip().split()[-1].rstrip("%"))
    return pressure < 4 and free >= (15 if case.model == "32" else 11)


def checkpoint(path, row):
    temp = path.with_suffix(".tmp")
    with temp.open("w") as f:
        json.dump(row, f)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def execute(folder, lock, deadline):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "worker.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for case in plan():
            output = folder / f"{case.name}.json"
            if output.exists():
                validate(json.loads(output.read_text()), case)
                continue
            failures = 0
            while True:
                remaining = deadline - time.time()
                if remaining < 30:
                    raise TimeoutError("Stopped at the configured deadline. Saved rows are intact.")
                try:
                    with lock.open("a") as handle:
                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        if memory_ready(case):
                            print(datetime.now(), "start", case.name, flush=True)
                            row = run(case, min(600, remaining - 10))
                            checkpoint(output, row)
                            print(datetime.now(), "saved", case.name, flush=True)
                            break
                except BlockingIOError:
                    pass
                except (subprocess.SubprocessError, ValueError) as exc:
                    failures += 1
                    print(datetime.now(), "trial failed", str(exc), flush=True)
                    if failures >= 3:
                        raise
                time.sleep(10)
            # Let other local workers acquire a shared resource lock between configurations.
            time.sleep(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path("scratch/scaling"))
    parser.add_argument("--lock", type=Path, default=Path("scratch/scaling/resource.lock"))
    parser.add_argument("--deadline", type=datetime.fromisoformat)
    args = parser.parse_args()
    deadline = args.deadline.timestamp() if args.deadline else time.time() + 6 * 3600
    execute(args.folder, args.lock, deadline)
