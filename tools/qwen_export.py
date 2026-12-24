"""Export Qwen2.5-0.5B-Instruct in bounded chunks, sharing MINF tensor records."""

import argparse
import json
import struct
import tempfile
import zlib
from dataclasses import astuple, dataclass
from pathlib import Path

import numpy as np
from export import pack

DIRECTORY = Path("models/qwen")


@dataclass(frozen=True)
class Shape:
    width: int
    heads: int
    kv_heads: int
    intermediate: int
    layers: int
    vocabulary: int
    context: int


QWEN = Shape(896, 14, 2, 4864, 24, 151936, 2048)
TINY = Shape(64, 4, 2, 96, 2, 83, 32)


def check_config(config):
    expected = {
        "model_type": "qwen2",
        "hidden_size": QWEN.width,
        "num_attention_heads": QWEN.heads,
        "num_key_value_heads": QWEN.kv_heads,
        "num_hidden_layers": QWEN.layers,
        "intermediate_size": QWEN.intermediate,
        "vocab_size": QWEN.vocabulary,
        "tie_word_embeddings": True,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000,
        "use_sliding_window": False,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Unexpected Qwen configuration for {key}")
    if config["max_position_embeddings"] < QWEN.context:
        raise ValueError("Insufficient context")


def layout(shape):
    d, f = shape.width, shape.intermediate
    k = shape.kv_heads * (d // shape.heads)
    yield "model.embed_tokens.weight", (shape.vocabulary, d)
    for layer in range(shape.layers):
        p = f"model.layers.{layer}."
        yield p + "input_layernorm.weight", (d,)
        for name, rows in (("q", d), ("k", k), ("v", k)):
            yield p + f"self_attn.{name}_proj.weight", (rows, d)
            yield p + f"self_attn.{name}_proj.bias", (rows,)
        yield p + "self_attn.o_proj.weight", (d, d)
        yield p + "post_attention_layernorm.weight", (d,)
        yield p + "mlp.gate_proj.weight", (f, d)
        yield p + "mlp.up_proj.weight", (f, d)
        yield p + "mlp.down_proj.weight", (d, f)
    yield "model.norm.weight", (d,)


def write_record(file, tensor, bits):
    """Backfill the length and checksum so the vocabulary never needs a full copy."""
    header = file.tell()
    file.write(bytes(12))
    checksum = 0
    for start in range(0, len(tensor), 1024):
        rows = tensor[start : start + 1024]
        if not isinstance(rows, np.ndarray):
            rows = rows.float().numpy()  # Expand only this BF16 slice.
        if not np.isfinite(rows).all():
            raise ValueError("Nonfinite weight")
        data = pack(rows, bits)
        file.write(data)
        checksum = zlib.crc32(data, checksum)
    end = file.tell()
    file.seek(header)
    file.write(struct.pack("<3I", bits, end - header - 12, checksum))
    file.seek(end)


def save(file, shape, get_tensor, bits):
    file.write(struct.pack("<4s8I", b"Q2MI", 1, *astuple(shape)))
    for name, dims in layout(shape):
        x = get_tensor(name)
        if tuple(x.shape) != dims:
            raise ValueError(f"Unexpected dimensions for {name}")
        write_record(file, x, bits if len(dims) == 2 else 32)


def export(bits):
    from safetensors import safe_open

    check_config(json.loads((DIRECTORY / "config.json").read_text()))
    output = DIRECTORY / ("fp32.minf" if bits == 32 else "int8.minf")
    with safe_open(DIRECTORY / "model.safetensors", framework="pt", device="cpu") as source:
        if set(source.keys()) != {name for name, _ in layout(QWEN)}:
            raise ValueError("Unexpected checkpoint tensor names")
        with tempfile.TemporaryDirectory(dir=DIRECTORY) as temp:
            path = Path(temp) / output.name
            with path.open("wb") as file:
                save(file, QWEN, source.get_tensor, bits)
            path.replace(output)
    print(output, output.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", choices=(32, 8), type=int, default=8)
    export(parser.parse_args().bits)
