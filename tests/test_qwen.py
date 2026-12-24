"""Exercise Q2MI through the CLI with a NumPy implementation and synthetic weights."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from export import pack
from qwen_export import TINY, layout, save

EXE = os.environ.get("QWEN_ENGINE", "build/qwen")


def reference(weights, ids):
    """Independent dense causal attention, expanding the KV heads explicitly."""
    width = TINY.width // TINY.heads
    length = len(ids)
    angles = np.outer(np.arange(length), 1_000_000 ** (-np.arange(0, width, 2) / width))
    phase = np.exp(1j * angles)[:, None, :]
    mask = np.triu(np.full((length, length), -np.inf), 1)

    def rotate(x):
        left, right = np.split(x, 2, axis=-1)
        result = (left + 1j * right) * phase
        return np.concatenate([result.real, result.imag], axis=-1)

    def norm(x, name):
        return weights[name] * x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-6)

    def qkv(letter, count):
        name = prefix + "self_attn." + letter + "_proj."
        values = z @ weights[name + "weight"].T + weights[name + "bias"]
        return values.reshape(length, count, width)

    tokens = weights["model.embed_tokens.weight"]
    x = tokens[ids].astype("f8")
    states = []
    for layer in range(TINY.layers):
        prefix = f"model.layers.{layer}."
        states.append(x)
        z = norm(x, prefix + "input_layernorm.weight")
        query = rotate(qkv("q", TINY.heads)).transpose(1, 0, 2)
        copies = TINY.heads // TINY.kv_heads
        key = rotate(qkv("k", TINY.kv_heads)).repeat(copies, axis=1).transpose(1, 2, 0)
        value = qkv("v", TINY.kv_heads).repeat(copies, axis=1).transpose(1, 0, 2)
        logits = query @ key / np.sqrt(width) + mask
        scores = np.exp(logits - logits.max(axis=-1, keepdims=True))
        attention = (scores / scores.sum(axis=-1, keepdims=True)) @ value
        y = attention.transpose(1, 0, 2).reshape(x.shape)
        x = x + y @ weights[prefix + "self_attn.o_proj.weight"].T
        z = norm(x, prefix + "post_attention_layernorm.weight")
        gate = z @ weights[prefix + "mlp.gate_proj.weight"].T
        up = z @ weights[prefix + "mlp.up_proj.weight"].T
        x = x + (up * gate / (1 + np.exp(-gate))) @ weights[prefix + "mlp.down_proj.weight"].T
    x = norm(x, "model.norm.weight")
    states.append(x)
    return np.stack(states), x[-1] @ tokens.T


def roundtrip(x):
    if x.ndim == 1:
        return x
    blocks = np.frombuffer(pack(x, 8), dtype="u1").reshape(-1, 34)
    scale = blocks[:, :2].copy().view("<f2").astype("f4")
    return (blocks[:, 2:].view("i1") * scale).reshape(x.shape)


class DecoderTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "tiny.q2mi"
        rng = np.random.default_rng(732)
        self.weights = {}
        for name, shape in layout(TINY):
            center = 1 if "norm" in name else 0
            self.weights[name] = rng.normal(center, 0.09, shape).astype("<f4")
        self.write(32)

    def write(self, bits):
        with self.path.open("wb") as file:
            save(file, TINY, self.weights.__getitem__, bits)

    def invoke(self, command, inputs, *args, valid=True):
        lines = [" ".join(map(str, ids)) for ids in inputs]
        proc = subprocess.run(
            [EXE, self.path, command, *args],
            input=("\n".join(lines) + "\n").encode(),
            env={**os.environ, "THREADS": "2"},
            capture_output=True,
            timeout=30,
        )
        if valid:
            self.assertEqual(proc.returncode, 0, proc.stderr)
        else:
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertTrue(proc.stderr)
        return proc.stdout

    def test_every_layer_and_cache(self):
        for bits in (32, 8):
            self.write(bits)
            if bits == 8 and os.environ.get("QWEN_FP32_ONLY") == "1":
                self.invoke("trace", [[1]], valid=False)
                continue
            weights = {k: roundtrip(v) if bits == 8 else v for k, v in self.weights.items()}
            for ids in [[4], [82, 32, 8, 0, 0, 41], list(range(TINY.context))]:
                with self.subTest(bits=bits, length=len(ids)):
                    states, logits = reference(weights, ids)
                    trace = np.frombuffer(self.invoke("trace", [ids]), dtype="<f4")
                    actual = trace[: states.size].reshape(states.shape)
                    np.testing.assert_allclose(actual, states, atol=2e-5, rtol=1e-5)
                    np.testing.assert_allclose(trace[states.size :], logits, atol=2e-5, rtol=1e-5)
                    cached = np.frombuffer(self.invoke("cached", [ids]), dtype="<f4")
                    np.testing.assert_allclose(cached, logits, atol=2e-5, rtol=1e-5)

    def test_reset_and_decode(self):
        prompts = [[51, 32, 21], [3, 7, 0], [51, 32, 21]]
        lines = self.invoke("generate", prompts, "8").splitlines()
        self.assertEqual(len(lines), len(prompts))
        for ids, line in zip(prompts, lines, strict=True):
            history = ids.copy()
            for _ in range(8):
                history.append(int(np.argmax(reference(self.weights, history)[1])))
            self.assertEqual(list(map(int, line.split())), history[len(ids) :])

    def test_bounds(self):
        for bad in [[], [1, -1], [83], [0] * 33, ["4x"]]:
            self.invoke("trace", [bad], valid=False)
        for count in ["0", "-1", "NaN", "33", "32"]:
            self.invoke("generate", [[1, 2]], count, valid=False)
        self.invoke("generate", [[1, 2]], "31")

    def test_reject_bad_archive(self):
        data = self.path.read_bytes()
        for bad in [data[:15], data[:-1], data + b"X"]:
            self.path.write_bytes(bad)
            self.invoke("trace", [[0]], valid=False)
        for offset in [0, 4, 8, 16, 24, 32, 36, 40, 44, 60]:
            changed = bytearray(data)
            changed[offset] ^= 255
            self.path.write_bytes(changed)
            self.invoke("trace", [[0]], valid=False)


if __name__ == "__main__":
    unittest.main()
