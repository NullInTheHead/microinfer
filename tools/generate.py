"""Convert text to GPT-2 token IDs and delegate all inference to C++."""

import argparse
import subprocess

from tokenizers import Tokenizer

parser = argparse.ArgumentParser()
parser.add_argument("prompt")
parser.add_argument("--engine", default="build/microinfer")
parser.add_argument("--weights", default="models/32.minf")
parser.add_argument("--tokens", type=int, default=50)
args = parser.parse_args()
codec = Tokenizer.from_file("models/tokenizer.json")
ids = codec.encode(args.prompt).ids
output = subprocess.check_output(
    [args.engine, args.weights, "generate", str(args.tokens)],
    text=True,
    input=" ".join(map(str, ids)),
)
print(codec.decode(ids + list(map(int, output.split()))))
