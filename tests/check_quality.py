"""Check that the longer perplexity sample uses matched windows and passes FP32 parity."""

import json
import math
import sys
from pathlib import Path


def read_quality(path):
    results = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        model = row["model"]
        if model in results:
            raise ValueError(f"Duplicate measurement for {model}")
        if row["windows"] != 4 or row["targets"] != 4 * 1023:
            raise ValueError(f"Unexpected test window count for {model}")
        ppl = row["perplexity"]
        if not math.isfinite(ppl) or ppl < 1:
            raise ValueError(f"Invalid perplexity for {model}")
        results[model] = ppl

    if set(results) != {"torch", "32", "8", "4"}:
        raise ValueError("Expected PyTorch, FP32, INT8 and INT4")
    if abs(results["32"] / results["torch"] - 1) > 0.01:
        raise ValueError("FP32 perplexity differs from the reference by more than 1%")
    return results


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) == 2 else Path("results/quality.jsonl")
    for model, value in read_quality(path).items():
        print(f"{model}: {value:.4f}")
