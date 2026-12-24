"""Replay a fixed WikiText-2 continuation on the two engines, one process per cell."""

import argparse
import fcntl
import hashlib
import json
import math
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

BASE = Path("scratch/matched")
LLAMA = "4663bd353c61c1136cd8a97b9908755e4ab30cec"
INPUTS = "18d9ddf8c2075cf7cd51aed4341f1fc67d7cc637812646dc4c6f1cdfaaa0cd06"
ENGINES = ("microinfer", "llama")
FORMATS = ("F32", "Q8_0", "Q4_0")
# Each decode consumes the exact same 128 IDs immediately following prompt position 511.
CELLS = {
    "opening": (2, 128),
    "loss": (2, 1024),
    "short": (2, 16),
    "single": (1, 128),
    "long": (2, 512),
    "closing": (2, 128),
}
TRIALS = 3


def plan():
    for i, cell in enumerate(CELLS):
        formats = FORMATS if cell != "closing" else FORMATS[::-1]
        for j, kind in enumerate(formats):
            engines = ENGINES if (i + j) % 2 == 0 else ENGINES[::-1]
            for engine in engines:
                yield f"{cell}-{kind}-{engine}"


def weights(kind, engine):
    if kind == "F32":
        return Path("models/32.minf" if engine == "microinfer" else "scratch/32.gguf")
    ext = "minf" if engine == "microinfer" else "gguf"
    return BASE / f"{kind}.{ext}"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def environment(ids):
    inputs = hashlib.sha256((" ".join(map(str, ids)) + "\n").encode()).hexdigest()
    if len(ids) != 1024 or inputs != INPUTS:
        raise ValueError("Unexpected WikiText-2 tokens")
    revision = subprocess.check_output(
        ["git", "-C", "scratch/llama", "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != LLAMA:
        raise ValueError("Unexpected llama.cpp revision")
    files = [BASE / e for e in ENGINES] + [weights(k, e) for k in FORMATS for e in ENGINES]
    files.extend([BASE / "F16.gguf", Path("compare/replay.cpp")])
    return dict(
        inputs=inputs,
        llama=revision,
        microinfer=subprocess.check_output(
            ["git", "log", "-1", "--format=%H", "--", "src"], text=True
        ).strip(),
        verified=json.loads((BASE / "checked.json").read_text()),
        sha256={str(f): sha(f) for f in files},
        platform=platform.platform(),
        compiler=subprocess.check_output(["c++", "--version"], text=True).splitlines()[0],
    )


def measure(name, ids, timeout):
    cell, kind, engine = name.split("-")
    threads, prefix = CELLS[cell]
    steps = 0 if cell == "loss" else 128
    tokens = ids if not steps else ids[512 - prefix : 512 + steps]
    argv = [
        BASE / engine,
        weights(kind, engine),
        str(threads),
        str(prefix),
        str(steps),
        str(TRIALS),
    ]
    with (BASE / "stderr.log").open("a") as log:
        text = subprocess.check_output(
            argv, text=True, input=" ".join(map(str, tokens)), stderr=log, timeout=timeout
        )
    if not steps:
        nll, targets = text.split()
        return dict(nll=float(nll), targets=int(targets))
    samples = []
    for line in text.splitlines():
        prefill, ttft, decode, first, last, rss = line.split()
        samples.append(
            dict(
                prefill_ms=float(prefill),
                ttft_ms=float(ttft),
                decode_ms=float(decode),
                first=int(first),
                last=int(last),
                peak_kib=int(rss),
            )
        )
    return dict(warmup=samples[0], trials=samples[1:])


def validate(name, result):
    if name.startswith("loss-"):
        nll = result["nll"]
        if result["targets"] != 1023 or not 0 < nll < 1023 * 100:
            raise ValueError(f"Invalid loss for {name}")
        return
    if len(result["trials"]) != TRIALS:
        raise ValueError(f"Incomplete timings for {name}")
    for sample in [result["warmup"], *result["trials"]]:
        if not (
            0 < sample["prefill_ms"] <= sample["ttft_ms"] < math.inf
            and 0 < sample["decode_ms"] < math.inf
            and sample["peak_kib"] > 0
            and 0 <= sample["first"] < 50257
            and 0 <= sample["last"] < 50257
        ):
            raise ValueError(f"Invalid sample for {name}")


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def ready(mac_power):
    if not mac_power:
        return True
    return shutil.disk_usage(BASE).free > 6 * 2**30 and "AC Power" in subprocess.check_output(
        ["pmset", "-g", "batt"], text=True, timeout=5
    )


def run(args):
    sys.path.insert(0, "tools")
    from ppl import windows

    stop = BASE / "STOP"
    deadline = time.monotonic() + args.seconds
    ids = windows(1)[0]
    env = environment(ids)
    state = BASE / "sweep.json"
    data = dict(environment=env, cells={})
    if state.exists():
        data = json.loads(state.read_text())
        if data["environment"] != env:
            raise ValueError("Inputs changed. Move scratch/matched/sweep.json before restarting")
    for name in plan():
        if name in data["cells"]:
            validate(name, data["cells"][name])
            continue
        with args.lock.open("a") as lock:
            while time.monotonic() < deadline and not stop.exists():
                if not ready(args.mac_power):
                    time.sleep(10)
                    continue
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(0.5)
            else:
                return
            print(time.strftime("%T"), "running", name, flush=True)
            try:
                result = measure(name, ids, min(600, max(1, deadline - time.monotonic())))
            except subprocess.TimeoutExpired:
                print("Incomplete cell will be retried on resume")
                return
            validate(name, result)
            data["cells"][name] = result
            save(state, data)
            print(time.strftime("%T"), "saved", name, flush=True)
        time.sleep(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=3600)
    parser.add_argument("--lock", type=Path, default=BASE / "shared.lock")
    parser.add_argument("--mac-power", action="store_true")
    args = parser.parse_args()
    with (BASE / "owner.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
