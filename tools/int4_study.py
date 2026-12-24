"""Compare fixed INT4 policies with the original engine and evaluation windows."""

import argparse
import json
import math
import os
from pathlib import Path

from export import export
from ppl import score, windows

# Each row specifies the token embedding precision, scale fitting and INT8 exceptions.
POLICIES = {
    "fit4": (4, True, ()),
    "fit4-centered": (4, True, ()),
    "embed8": (8, False, ()),
    "embed4-only": (4, True, ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")),
    "fit4-embed8": (8, True, ()),
    "attention8": (8, True, ("attn.c_attn", "attn.c_proj")),
    "mlp-output8": (8, True, ("mlp.c_proj",)),
    "mlp8": (8, True, ("mlp.c_fc", "mlp.c_proj")),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("policy", choices=[*POLICIES, "32", "4", "8"])
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument(
        "--export-only", action="store_true", help="Write a policy checkpoint without scoring"
    )
    args = parser.parse_args()
    if args.export_only and args.policy not in POLICIES:
        parser.error("Use tools/export.py to export baseline checkpoints")
    if args.offset < 0 or args.count < 1:
        parser.error("Expected a non-negative offset and a positive window count")
    os.environ.update(THREADS="2", TILE="64")
    name = args.policy
    path = Path("models") / f"{name}.minf"
    if name in POLICIES:
        embed, fit, protect = POLICIES[name]
        tmp = path.with_suffix(".tmp")
        export(tmp, False, 4, embed, fit_int4=fit, protect=protect, center=name == "fit4-centered")
        tmp.replace(path)
        if args.export_only:
            print(path)
            return
    data = windows(args.offset + args.count)[args.offset :]
    n = len(data) * 1023
    nll = score(data, name)
    print(
        json.dumps(
            dict(
                policy=name,
                offset=args.offset,
                windows=len(data),
                targets=n,
                bytes=path.stat().st_size,
                perplexity=math.exp(nll / n),
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
