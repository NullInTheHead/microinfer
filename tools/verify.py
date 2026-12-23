"""Compare C++ hidden states, final-position logits and greedy tokens to PyTorch."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from export import weights

torch.set_num_threads(2)


class Reference:
    def __init__(self, tiny):
        arrays, self.heads, self.layers = weights(tiny)
        self.w = {k: torch.from_numpy(v) for k, v in arrays.items()}

    @torch.inference_mode()
    def step(self, ids, cache=None, all_positions=False):
        w = self.w
        offset = cache[0][0].shape[1] if cache else 0
        n = len(ids)
        x = w["wte.weight"][ids] + w["wpe.weight"][offset : offset + n]
        d = x.shape[-1]
        states, updated = [x], []

        def ln(a, name):
            return F.layer_norm(a, [d], w[name + ".weight"], w[name + ".bias"])

        def linear(a, name):
            return torch.addmm(w[name + ".bias"], a, w[name + ".weight"])

        for i in range(self.layers):
            p = f"h.{i}."
            qkv = linear(ln(x, p + "ln_1"), p + "attn.c_attn")
            q, k, v = qkv.reshape(n, 3, self.heads, -1).permute(1, 2, 0, 3)
            if cache:
                k = torch.cat([cache[i][0], k], dim=1)
                v = torch.cat([cache[i][1], v], dim=1)
            updated.append((k, v))
            a = F.scaled_dot_product_attention(q, k, v, is_causal=not cache)
            x = x + linear(a.transpose(0, 1).reshape(n, d), p + "attn.c_proj")
            z = linear(ln(x, p + "ln_2"), p + "mlp.c_fc")
            x = x + linear(F.gelu(z, approximate="tanh"), p + "mlp.c_proj")
            states.append(x)
        out = ln(x if all_positions else x[-1], "ln_f") @ w["wte.weight"].T
        return states, out, updated


def prompts(tiny):
    if tiny:
        return [[2], [1, 3, 4, 5], [64, 60, 2, 9, 3, 45, 66], [3] * 32]
    from tokenizers import Tokenizer

    codec = Tokenizer.from_file("models/tokenizer.json")
    return [
        codec.encode(s).ids
        for s in [
            "Hi",
            "The capital of France is",
            "héllo 世界 🤖",
            "wind " * 60,
            "def square(n):\n    return",
            "2 + 2 =",
            "Once upon a time in a small town",
            "A short sentence. " * 52,
        ]
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--output")
    parser.add_argument(
        "--strict", action="store_true", help="Fail any hidden-state error over 0.001"
    )
    parser.add_argument("--audit", help="Check a saved JSON result without running the model")
    args = parser.parse_args()
    if args.audit:
        check_results(json.loads(Path(args.audit).read_text()), args.strict)
        return
    cases = prompts(args.tiny)
    model = "tests/tiny.minf" if args.tiny else "models/32.minf"
    base = [os.environ.get("ENGINE", "build/microinfer"), model]
    data = "".join(" ".join(map(str, ids)) + "\n" for ids in cases).encode()
    trace = memoryview(subprocess.check_output(base + ["trace"], input=data))
    greedy = subprocess.check_output(base + ["generate", "50"], input=data).splitlines()
    ref = Reference(args.tiny)
    results = []
    for seed, actual in zip(cases, greedy, strict=True):
        states, y, cache = ref.step(seed)
        errors = []
        for t in states + [y]:
            arr = np.frombuffer(trace, dtype="<f4", count=t.numel()).reshape(t.shape)
            trace = trace[arr.nbytes :]
            errors.append(float(np.max(np.abs(arr - t.numpy()))))
        tokens = [int(y.argmax())]
        for _ in range(49):
            _, y, cache = ref.step(tokens[-1:], cache)
            tokens.append(int(y.argmax()))
        row = dict(
            length=len(seed),
            hidden_target_met=max(errors[:-1]) <= 1e-3,
            hidden_max_abs=errors[:-1],
            logits_max_abs=errors[-1],
            greedy_match=tokens == list(map(int, actual.split())),
        )
        results.append(row)
        print(len(seed), max(errors[:-1]), errors[-1], row["greedy_match"], flush=True)
    assert not trace
    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=2) + "\n")
    check_results(results, args.strict)


def check_results(results, strict):
    misses = sum(max(r["hidden_max_abs"]) > 1e-3 for r in results)
    print(f"Hidden-state absolute target (0.001): {len(results) - misses}/{len(results)} passed")
    if not results or (misses and strict):
        raise SystemExit("Strict hidden-state target unmet")
    assert all(
        r["greedy_match"] and r["logits_max_abs"] <= 1e-2 and max(r["hidden_max_abs"]) <= 1e-2
        for r in results
    )


if __name__ == "__main__":
    main()
