"""Resume a bounded, single-policy evaluation of centered GPT-2 INT4 weights."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

from corpus_report import EXPECTED, WINDOWS

ENGINE = Path("build/microinfer")
MODEL = Path("models/fit4-centered.minf")
TARGETS = 1023


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def environment(windows):
    encoded = json.dumps(windows, separators=(",", ":")).encode()
    fingerprint = hashlib.sha256(encoded).hexdigest()
    if len(windows) != WINDOWS or fingerprint != EXPECTED:
        raise ValueError("Tokenized windows differ from the published corpus")
    return dict(
        inputs=fingerprint, binary=digest(ENGINE), weight_sha256=digest(MODEL), threads=2, tile=64
    )


def load(path, env):
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    if data["environment"] != env:
        raise ValueError("Checkpoint inputs changed. Use a new --state path")
    losses = data["window_nll"]
    if not isinstance(losses, list) or len(losses) > WINDOWS:
        raise ValueError("Invalid window count")
    if any(not math.isfinite(loss) or loss <= 0 for loss in losses):
        raise ValueError("Invalid loss in checkpoint")
    return losses


def save(path, env, losses):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(environment=env, window_nll=losses), indent=2) + "\n")
    tmp.replace(path)


def score(ids, timeout):
    line = subprocess.check_output(
        [ENGINE, MODEL, "ppl"],
        env=dict(os.environ, THREADS="2", TILE="64"),
        input=" ".join(map(str, ids)) + "\n",
        text=True,
        timeout=timeout,
    )
    nll, count = line.split()
    value = float(nll)
    if int(count) != TARGETS or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid engine output {line!r}")
    return value


def describe(losses):
    if not losses:
        return "0 windows completed"
    targets = len(losses) * TARGETS
    ppl = math.exp(math.fsum(losses) / targets)
    return f"{len(losses)}/{WINDOWS} windows, {targets} targets, perplexity {ppl:.6f}"


def ready(state, safe_power):
    if not safe_power:
        return True
    if shutil.disk_usage(state.parent).free < 6 * 2**30:
        return False
    return "AC Power" in subprocess.check_output(["pmset", "-g", "batt"], text=True, timeout=5)


def run(state, lock, count, deadline, safe_power=False):
    stop = state.with_name("STOP")
    while not ready(state, safe_power):
        if stop.exists() or time.monotonic() >= deadline:
            return
        time.sleep(15)

    from ppl import windows

    data = windows(0)
    env = environment(data)
    losses = load(state, env)
    print(describe(losses), flush=True)
    for ids in data[len(losses) : len(losses) + count]:
        with lock.open("a") as shared:
            while time.monotonic() < deadline:
                if stop.exists():
                    return
                if not ready(state, safe_power):
                    time.sleep(15)
                    continue
                try:
                    fcntl.flock(shared, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(0.5)
            else:
                return
            if digest(ENGINE) != env["binary"] or digest(MODEL) != env["weight_sha256"]:
                raise ValueError("Engine or model changed during evaluation")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            try:
                loss = score(ids, remaining)
            except subprocess.TimeoutExpired:
                print("Time budget reached. The unfinished window will be retried.")
                return
            losses.append(loss)
            save(state, env, losses)
        print(describe(losses), flush=True)
        if len(losses) % 4 == 0 and len(losses) < WINDOWS:
            time.sleep(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=Path("scratch/centered/results.json"))
    parser.add_argument("--lock", type=Path, help="Optional shared POSIX lock for other jobs")
    parser.add_argument(
        "--mac-power", action="store_true", help="Wait on battery or below 6 GiB free on macOS"
    )
    parser.add_argument("--count", type=int, default=4, help="Maximum new windows this run")
    parser.add_argument("--seconds", type=int, default=900, help="Wall-time budget for scoring")
    args = parser.parse_args()
    if not 0 <= args.count <= WINDOWS or not 1 <= args.seconds <= 86400:
        parser.error("Expected 0..280 windows and 1..86400 seconds")
    state = args.state
    if state.suffix != ".json":
        parser.error("Use a .json checkpoint filename")
    state.parent.mkdir(exist_ok=True, parents=True)
    with state.with_suffix(".lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(
            state,
            args.lock or state.with_suffix(".shared"),
            args.count,
            time.monotonic() + args.seconds,
            args.mac_power,
        )


if __name__ == "__main__":
    main()
