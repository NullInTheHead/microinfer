"""Export output-major linear weights, optionally quantizing in blocks of 32."""

import argparse
import struct
import zlib
from pathlib import Path

import numpy as np


def tiny():
    rng = np.random.default_rng(42)

    def weight(*shape):
        return rng.normal(0, 0.08, shape).astype("<f4")

    d = 32
    w = {"wte.weight": weight(67, d), "wpe.weight": weight(96, d)}
    for layer in range(2):
        p = f"h.{layer}."
        for name, m, n in [
            ("attn.c_attn", d, 3 * d),
            ("attn.c_proj", d, d),
            ("mlp.c_fc", d, 4 * d),
            ("mlp.c_proj", 4 * d, d),
        ]:
            w[p + name + ".weight"] = weight(m, n)
            w[p + name + ".bias"] = weight(n)
        for name in ["ln_1", "ln_2"]:
            w[p + name + ".weight"] = 1 + weight(d)
            w[p + name + ".bias"] = weight(d)
    w["ln_f.weight"] = 1 + weight(d)
    w["ln_f.bias"] = weight(d)
    return w


def weights(small):
    if small:
        return tiny(), 4, 2
    from safetensors.numpy import load_file

    return load_file("models/gpt2.safetensors"), 12, 12


def pack(x, bits, *, fit_int4=False):
    if bits == 32:
        return x.astype("<f4", copy=False).tobytes()
    limit = (1 << (bits - 1)) - 1
    blocks = x.reshape(-1, 32)
    scales = (np.abs(blocks).max(axis=1) / limit).astype("<f2")
    if bits == 4 and fit_int4:
        from int4_scales import fit_block_scales

        scales = fit_block_scales(blocks, scales)
    scaled = blocks / np.where(scales == 0, 1, scales).astype(np.float32)[:, None]
    lower = -8 if bits == 4 and fit_int4 else -limit
    q = np.rint(scaled).clip(lower, limit).astype(np.int8).view(np.uint8)
    if bits == 4:
        q = (q[:, ::2] & 15) | (q[:, 1::2] << 4)
    return np.concatenate([scales.view("u1").reshape(-1, 2), q], axis=1).tobytes()


def center_embeddings(tokens, positions):
    """Remove the shared vocabulary vector, preserving the sum at every position.

    With tied output weights the unquantized logits shift by one constant per
    position. Softmax cancels that shift. Quantization can change this relation.
    """
    mean = tokens.mean(axis=0, dtype=np.float64).astype(tokens.dtype)
    return tokens - mean, positions + mean


def export(path, small, bits, embed, *, fit_int4=False, protect=(), center=False):
    w, heads, layers = weights(small)
    if center:
        w["wte.weight"], w["wpe.weight"] = center_embeddings(w["wte.weight"], w["wpe.weight"])
    vocab, width = w["wte.weight"].shape
    context = len(w["wpe.weight"])
    with open(path, "wb") as f:
        f.write(struct.pack("<4s6I", b"MINF", 1, width, heads, layers, vocab, context))

        def put(key, precision=32, transpose=False):
            x = w[key]
            if transpose:
                x = x.T.copy()
            data = pack(x, precision, fit_int4=fit_int4)
            f.write(struct.pack("<3I", precision, len(data), zlib.crc32(data)))
            f.write(data)

        put("wte.weight", embed)
        put("wpe.weight")
        for layer in range(layers):
            for name in ["ln_1", "attn.c_attn", "attn.c_proj", "ln_2", "mlp.c_fc", "mlp.c_proj"]:
                prefix = f"h.{layer}.{name}."
                linear = not name.startswith("ln")
                precision = 8 if name in protect else bits
                put(prefix + "weight", precision if linear else 32, transpose=linear)
                put(prefix + "bias")
        put("ln_f.weight")
        put("ln_f.bias")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--bits", type=int, choices=(4, 8, 32), default=32)
    parser.add_argument("--embed", type=int, choices=(4, 8, 32))
    args = parser.parse_args()
    export(args.output, args.tiny, args.bits, args.embed or args.bits)
