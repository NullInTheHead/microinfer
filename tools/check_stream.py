"""Compare the native text server and the ID-level GPT-2 CLI on one checkpoint."""

import argparse
import json
import subprocess
from pathlib import Path

from chat import generate
from tokenizers import Tokenizer

PROMPTS = [
    "The capital of France is",
    "def square(n):\n    return",
    "東京から हिन्दी 🌱",
    "The capital of France is",
]


def check(folder, weights, tokenizer):
    oracle = Tokenizer.from_file(str(tokenizer))
    tokens = [oracle.encode(s).ids for s in PROMPTS]
    payload = "".join(" ".join(map(str, row)) + "\n" for row in tokens)
    raw = subprocess.check_output(
        [folder / "microinfer", weights, "generate", "8"], text=True, input=payload, timeout=180
    )
    expected = [list(map(int, row.split())) for row in raw.splitlines()]
    command = [folder / "microinfer_stream", weights, tokenizer]
    results = []
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        for i, (text, ids) in enumerate(zip(PROMPTS, expected, strict=True)):
            if i == 1:
                for bad in ("", " hello" * 1024):
                    try:
                        list(generate(proc, bad, 8))
                    except ValueError:
                        continue
                    raise ValueError("An invalid request was accepted")
            pieces = list(generate(proc, text, 8))
            actual = [token for token, _ in pieces]
            if 50256 in ids:
                ids = ids[: ids.index(50256)]
            response = b"".join(piece for _, piece in pieces).decode(errors="replace")
            if actual != ids or response != oracle.decode(ids):
                raise ValueError(f"Stream mismatch on prompt {i}")
            results.append(actual)
    if proc.returncode != 0 or results[0] != results[-1]:
        raise ValueError("Failed to reset or shut down cleanly")
    print(json.dumps(dict(prompt_lengths=list(map(len, tokens)), generated=results)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build-text"))
    parser.add_argument("--weights", type=Path, default=Path("models/32.minf"))
    parser.add_argument("--tokenizer", type=Path, default=Path("models/tokenizer.json"))
    args = parser.parse_args()
    check(args.build_dir, args.weights, args.tokenizer)
