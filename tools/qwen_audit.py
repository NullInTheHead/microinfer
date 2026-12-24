"""Recount greedy matches and verify server records without a model or PyTorch."""

import json
import math
import re
from pathlib import Path

from qwen_reference import PROMPTS, SOURCE, STEPS

EOS = {151643, 151645}
OUTPUT = Path("results/qwen.json")
ARM_OUTPUT = Path("results/qwen-arm.json")
HIDDEN_LIMIT = 0.001
LOGIT_LIMIT = 0.01


def stream_check(lines, ids, expected):
    """EOS is returned by the numerical driver, suppressed by the stream."""
    output = []
    for line in lines:
        fields = line.split("\t")
        if fields[0] == "token" and len(fields) == 3:
            if not bytes.fromhex(fields[2]):
                raise ValueError("Empty decoded token")
            output.append(int(fields[1]))
        elif fields[0] == "done" and len(fields) == 4:
            stop = next((i for i, token in enumerate(expected) if token in EOS), STEPS)
            reason = "stop" if stop < STEPS else "length"
            if fields[1:] != [str(len(ids)), str(stop), reason] or output != expected[:stop]:
                raise ValueError("Stream disagrees with token-ID generation")
            return len(output)
        else:
            raise ValueError("Malformed stream record")
    raise ValueError("Unterminated stream")


def summary(report, tag):
    rows = report[tag]["rows"]
    if len(rows) != len(PROMPTS):
        raise ValueError("Missing observations")
    logits = max(r["logit_max"] for r in rows)
    hidden = max(max(r["hidden_max_per_state"]) for r in rows)
    exact, first, positions, total = 0, 0, 0, 0
    for prompt, row in zip(report["reference"]["prompts"], rows, strict=True):
        ref = prompt["continuation"]
        actual = row["continuation"][: len(ref)]
        total += len(ref)
        exact += ref == actual
        first += ref[0] == actual[0]
        positions += sum(a == b for a, b in zip(ref, actual, strict=True))
    return dict(
        prompts=len(rows),
        exact=exact,
        first=first,
        positions=positions,
        total=total,
        hidden_max=hidden,
        logit_max=logits,
    )


def check_row(row):
    seq = row["continuation"]
    states = row["hidden_max_per_state"]
    if len(seq) != STEPS or len(states) != 25:
        raise ValueError("Incomplete numerical comparison")
    if any(type(token) is not int or not 0 <= token < 151936 for token in seq):
        raise ValueError("Invalid output token")
    errors = [*states, row["logit_mean"], row["logit_max"]]
    if not all(math.isfinite(value) and value >= 0 for value in errors):
        raise ValueError("Invalid measurement")
    if row["logit_mean"] > row["logit_max"]:
        raise ValueError("Mean exceeds maximum error")


def check_arm(report, baseline=None):
    """Gate live results and optionally tie an archived run to the published FP32 export."""
    current = report["arm"]
    if baseline is not None:
        if report["reference"] != baseline["reference"]:
            raise ValueError("Arm reference differs from the published prompts or traces")
        if current["weights"] != baseline["fp32"]["weights"]:
            raise ValueError("Arm comparison used a different FP32 export")
    if not re.fullmatch("[0-9a-f]{64}", current["binaries"].get("qwen_arm", "")):
        raise ValueError("Missing Arm executable digest")
    for row in current["rows"]:
        check_row(row)
    result = summary(report, "arm")
    if current["summary"] != result:
        raise ValueError("Stale Arm summary")
    if result["hidden_max"] > HIDDEN_LIMIT or result["logit_max"] > LOGIT_LIMIT:
        raise ValueError("Arm numerical tolerance exceeded")
    if result["exact"] != len(PROMPTS) or result["positions"] != result["total"]:
        raise ValueError("Arm greedy continuation mismatch")


def check(report):
    reference = report["reference"]
    if reference["source"] != SOURCE or reference["steps"] != STEPS:
        raise ValueError("Unexpected checkpoint or length cap")
    if tuple(r["prompt"] for r in reference["prompts"]) != PROMPTS:
        raise ValueError("Unexpected prompts")
    for prompt in reference["prompts"]:
        seq = prompt["continuation"]
        if not seq or len(seq) > STEPS or (len(seq) < STEPS and seq[-1] not in EOS):
            raise ValueError("Truncated reference")
        if EOS.intersection(seq[:-1]) or not prompt["ids"]:
            raise ValueError("Invalid prompt or stop position")
    for tag in ("fp32", "int8"):
        current = report[tag]
        lines = iter(current["stream"])
        for row, prompt in zip(current["rows"], reference["prompts"], strict=True):
            check_row(row)
            seq = row["continuation"]
            if stream_check(lines, prompt["ids"], seq) != row["stream_tokens"]:
                raise ValueError("Stream length changed")
        if next(lines, None) is not None or summary(report, tag) != current["summary"]:
            raise ValueError("Unexpected server records or stale summary")
        print(tag, current["summary"])


if __name__ == "__main__":
    baseline = json.loads(OUTPUT.read_text())
    check(baseline)
    arm = json.loads(ARM_OUTPUT.read_text())
    check_arm(arm, baseline)
    print("arm", arm["arm"]["summary"])
