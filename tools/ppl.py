"""Score aligned WikiText-2 raw test windows; --windows 0 scores all full windows."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from urllib.request import urlretrieve

import pyarrow.parquet as pq
from tokenizers import Tokenizer


def windows(limit):
    f = Path("models/test.parquet")
    if not f.exists():
        urlretrieve(
            "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
            "wikitext-2-raw-v1/test-00000-of-00001.parquet",
            f,
        )
    digest = hashlib.sha256(f.read_bytes()).hexdigest()
    if digest != "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91":
        raise ValueError("Dataset checksum mismatch")
    codec = Tokenizer.from_file("models/tokenizer.json")
    texts = pq.read_table(f)["text"].to_pylist()
    ids = codec.encode("\n\n".join(texts)).ids
    count = len(ids) // 1024
    if limit and not 0 < limit <= count:
        raise ValueError(f"Choose 0..{count} windows")
    return [ids[i * 1024 : (i + 1) * 1024] for i in range(limit or count)]


def score(data, name):
    if name == "torch":
        import torch
        from verify import Reference

        ref = Reference(False)
        total = 0
        for ids in data:
            _, y, _ = ref.step(ids, all_positions=True)
            total += torch.nn.functional.cross_entropy(
                y[:-1], torch.tensor(ids[1:]), reduction="sum"
            ).item()
        return total
    payload = "".join(" ".join(map(str, x)) + "\n" for x in data)
    out = subprocess.check_output(
        ["build/microinfer", f"models/{name}.minf", "ppl"], text=True, input=payload
    )
    rows = [s.split() for s in out.splitlines()]
    assert len(rows) == len(data) and all(int(n) == 1023 for _, n in rows)
    return sum(float(loss) for loss, _ in rows)


if __name__ == "__main__":
    import math

    parser = argparse.ArgumentParser()
    parser.add_argument("--windows", type=int, default=1)
    parser.add_argument("--models", nargs="+", default=["torch", "32", "8", "4"])
    args = parser.parse_args()
    data = windows(args.windows)
    for name in args.models:
        nll = score(data, name)
        n = len(data) * 1023
        print(
            json.dumps(
                dict(model=name, windows=len(data), targets=n, perplexity=math.exp(nll / n))
            ),
            flush=True,
        )
