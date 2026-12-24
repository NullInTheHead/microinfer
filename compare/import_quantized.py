"""Import pure Q4_0 and Q8_0 GGUF files with exact, block-by-block verification."""

import json
import struct
import zlib
from pathlib import Path

import gguf
import numpy as np
from qblocks import expand, from_q4

ROOT = Path("scratch/matched")


def import_model(bits):
    kind = f"Q{bits}_0"
    source = gguf.GGUFReader(str(ROOT / f"{kind}.gguf"))
    tensors = {t.name: t for t in source.tensors}
    # The FP32 exporter preserves MINF order. llama-quantize reorders tensors.
    original = gguf.GGUFReader("scratch/32.gguf")
    if len(tensors) != 148 or len(original.tensors) != len(tensors):
        raise ValueError("Expected all 148 tensors of GPT-2 small")
    path = ROOT / f"{kind}.minf"
    checked = 0
    with path.with_suffix(".tmp").open("wb") as f:
        f.write(struct.pack("<4s6I", b"MINF", 1, 768, 12, 12, 50257, 1024))
        for ref in original.tensors:
            tensor = tensors.pop(ref.name)
            if not np.array_equal(tensor.shape, ref.shape):
                raise ValueError(f"Unexpected shape for {ref.name}")
            if ref.data.ndim < 2 or ref.name == "position_embd.weight":
                if tensor.tensor_type.name != "F32" or not np.array_equal(tensor.data, ref.data):
                    raise ValueError(f"Changed FP32 tensor {ref.name}")
                data = tensor.data
                precision = 32
            else:
                if tensor.tensor_type.name != kind:
                    raise ValueError(f"Expected {kind} for {ref.name}")
                precision = bits
                raw = tensor.data.reshape(-1, 2 + 4 * bits)
                data = np.empty_like(raw)
                for i in range(0, len(raw), 8192):
                    batch = raw[i : i + 8192]
                    packed = from_q4(batch) if bits == 4 else batch
                    expected = gguf.dequantize(batch, tensor.tensor_type)
                    if not np.array_equal(expected, expand(packed, bits)):
                        raise ValueError(f"Repacking changed {ref.name} at block {i}")
                    data[i : i + len(batch)] = packed
                    checked += expected.size
            f.write(struct.pack("<3I", precision, data.nbytes, zlib.crc32(data)))
            f.write(data)
    path.with_suffix(".tmp").replace(path)
    return checked


if __name__ == "__main__":
    counts = {f"Q{b}_0": import_model(b) for b in (4, 8)}
    print(counts)
    (ROOT / "checked.json").write_text(json.dumps(counts) + "\n")
