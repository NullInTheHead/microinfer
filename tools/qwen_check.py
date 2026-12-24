"""Compare cached C++ generation and every prompt state to captured Qwen2 traces."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from qwen_audit import stream_check, summary
from qwen_export import DIRECTORY, QWEN
from qwen_reference import PROMPTS, SCRATCH, SOURCE, STEPS, chat, digest


def inputs():
    ref = json.loads((SCRATCH / "reference.json").read_text())
    prompts = ref["prompts"]
    if ref["source"] != SOURCE or ref["steps"] != STEPS:
        raise ValueError("Wrong reference checkpoint or step count")
    if tuple(row["prompt"] for row in prompts) != PROMPTS:
        raise ValueError("Reference prompts changed")
    for i, row in enumerate(prompts):
        if digest(SCRATCH / f"prompt-{i}.npz") != row["digest"]:
            raise ValueError(f"Reference changed for prompt {i}")
    return ref


def collect(build, tags):
    ref = inputs()
    ids = "".join(" ".join(map(str, row["ids"])) + "\n" for row in ref["prompts"])
    requests = "".join(f"generate\t{STEPS}\t{chat(p).encode().hex()}\n" for p in PROMPTS)
    for tag in tags:
        diagnostic = tag == "arm"
        name = "qwen_arm" if diagnostic else "qwen"
        weights = DIRECTORY / ("fp32.minf" if diagnostic else f"{tag}.minf")
        commands = {
            "trace": ([build / name, weights, "trace"], ids),
            "greedy": ([build / name, weights, "generate", str(STEPS)], ids),
        }
        if not diagnostic:
            commands["stream"] = (
                [build / "qwen_stream", weights, DIRECTORY / "tokenizer.json"],
                requests,
            )
        binaries = {cmd[0] for cmd, _ in commands.values()}
        for name, (command, data) in commands.items():
            print(f"Checking {tag} {name}", flush=True)
            result = subprocess.run(
                command,
                input=data.encode(),
                stdout=subprocess.PIPE,
                check=True,
                timeout=900,
                env=dict(os.environ, THREADS="2"),
            )
            (SCRATCH / f"{tag}.{name}").write_bytes(result.stdout)
        info = {
            "weights": digest(weights),
            "binaries": {path.name: digest(path) for path in sorted(binaries)},
        }
        (SCRATCH / f"{tag}.json").write_text(json.dumps(info))


def compare(tag, ref):
    logits_size = QWEN.vocabulary
    trace = np.fromfile(SCRATCH / f"{tag}.trace", dtype="<f4")
    greedy = (SCRATCH / f"{tag}.greedy").read_text().splitlines()
    records = [] if tag == "arm" else (SCRATCH / f"{tag}.stream").read_text().splitlines()
    stream = iter(records)
    rows = []
    for i, (row, generated) in enumerate(zip(ref["prompts"], greedy, strict=True)):
        tokens = list(map(int, generated.split()))
        if len(tokens) != STEPS:
            raise ValueError("Wrong decode length")
        with np.load(SCRATCH / f"prompt-{i}.npz", allow_pickle=False) as data:
            hidden = data["hidden"]
            logits = data["logits"]
        if hidden.shape != (QWEN.layers + 1, len(row["ids"]), QWEN.width):
            raise ValueError("Invalid reference shape")
        states = trace[: hidden.size].reshape(hidden.shape)
        scores = trace[hidden.size : hidden.size + logits_size]
        trace = trace[hidden.size + logits_size :]
        errors = np.abs(states - hidden).max(axis=(1, 2))
        diff = np.abs(scores - logits)
        if not np.isfinite(errors).all() or not np.isfinite(diff).all():
            raise ValueError("Nonfinite trace")
        if tokens[0] != scores.argmax() or row["continuation"][0] != logits.argmax():
            raise ValueError("Greedy token disagrees with trace")
        rows.append(
            dict(
                hidden_max_per_state=errors.tolist(),
                logit_max=float(diff.max()),
                logit_mean=float(diff.mean(dtype=np.float64)),
                continuation=tokens,
            )
        )
        if tag != "arm":
            rows[-1]["stream_tokens"] = stream_check(stream, row["ids"], tokens)
    if trace.size or next(stream, None) is not None:
        raise ValueError("Unexpected trailing records")
    comparison = {**json.loads((SCRATCH / f"{tag}.json").read_text()), "rows": rows}
    if tag != "arm":
        comparison["stream"] = records
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path("build"))
    parser.add_argument("--reuse", action="store_true", help="Read existing C++ traces")
    parser.add_argument(
        "--arm", action="store_true", help="Test only the FP32 Arm diagnostic without streaming"
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    tags = ("arm",) if args.arm else ("fp32", "int8")
    out = args.out or SCRATCH / ("arm-candidate.json" if args.arm else "candidate.json")
    if not args.reuse:
        collect(args.build, tags)
    ref = inputs()
    report = {"reference": ref}
    for tag in tags:
        report[tag] = compare(tag, ref)
        report[tag]["summary"] = summary(report, tag)
        print(tag, report[tag]["summary"])
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    if args.arm:
        result = report["arm"]["summary"]
        if (
            result["hidden_max"] > 0.001
            or result["logit_max"] > 0.01
            or result["exact"] != result["prompts"]
        ):
            raise SystemExit("Arm numerical check failed. Inspect the candidate report.")


if __name__ == "__main__":
    main()
