import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, "tools")
from export import center_embeddings, export, pack, tiny

with TemporaryDirectory() as tmp:
    f = Path(tmp) / "tiny.minf"
    export(f, True, 32, 32)
    assert f.read_bytes() == Path("tests/tiny.minf").read_bytes()
    raw = bytearray(f.read_bytes())
    raw[60] ^= 1
    f.write_bytes(raw)
    bad = subprocess.run(["build/microinfer", f, "info"], capture_output=True)
    assert bad.returncode and b"checksum" in bad.stderr
    for bits in [4, 8]:
        export(f, True, bits, bits)
        subprocess.run(["build/microinfer", f, "generate", "5"], input=b"1 2", check=True)

rng = np.random.default_rng(42)
xs = rng.standard_normal((31, 32)).astype("f4")
xs[0] = 0
for bits in [4, 8]:
    data = np.frombuffer(pack(xs, bits), dtype="u1").reshape(len(xs), -1)
    scale = data[:, :2].copy().view("<f2").astype("f4")
    if bits == 8:
        codes = data[:, 2:].view("i1")
    else:
        z = data[:, 2:]
        codes = np.stack([z & 15, z >> 4], axis=-1).reshape(xs.shape).astype("i1")
        codes[codes >= 8] -= 16
    # Allow for the scale rounding down when stored as fp16.
    assert np.all(np.abs(xs - codes * scale) <= scale * 0.5 + np.abs(xs) * 0.0005)

# Fitting is opt-in. It must never increase squared error for an individual block.
xs[1, 0] = -50
xs[2, 0] = 50
errors = []
for fit in (False, True):
    packed = np.frombuffer(pack(xs, 4, fit_int4=fit), dtype="u1").reshape(len(xs), 18)
    scales = packed[:, :2].copy().view("<f2").astype("f4")
    z = packed[:, 2:]
    codes = np.stack([z & 15, z >> 4], axis=-1).reshape(xs.shape).astype("i1")
    codes[codes >= 8] -= 16
    errors.append(np.sum((xs - scales * codes) ** 2, axis=1))
assert np.all(errors[1] <= errors[0] + 1e-6)
assert errors[1].sum() < errors[0].sum()
with TemporaryDirectory() as tmp:
    mixed = Path(tmp) / "mixed.minf"
    export(mixed, True, 4, 8, fit_int4=True, protect=("attn.c_attn",))
    subprocess.run(["build/microinfer", mixed, "generate", "5"], input=b"1 2", check=True)

# Centering should preserve transformer inputs and softmax before compression.
weights = tiny()
tokens, positions = weights["wte.weight"], weights["wpe.weight"]
centered, shifted = center_embeddings(tokens, positions)
np.testing.assert_allclose(centered.mean(axis=0), 0, atol=1e-7)
np.testing.assert_allclose(centered[:, None] + shifted, tokens[:, None] + positions, atol=1e-7)
hidden = rng.standard_normal((16, tokens.shape[1])).astype("f4")


def log_probs(x):
    return x - np.logaddexp.reduce(x, axis=1, keepdims=True)


np.testing.assert_allclose(log_probs(hidden @ centered.T), log_probs(hidden @ tokens.T), atol=3e-6)
