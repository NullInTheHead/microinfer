"""Repackage existing GPT-2 MINF data into GGUF without rounding the weights again."""

import json
import struct
import sys
import zlib
from pathlib import Path

import gguf
import numpy as np

bits = int(sys.argv[1])
if bits not in [32, 8]:
    raise ValueError("Only FP32 and Q8_0 are compatible")
path = Path(f"models/{bits}.minf")
writer = gguf.GGUFWriter(f"scratch/{bits}.gguf", "gpt2")
writer.add_name("GPT-2")
writer.add_block_count(12)
writer.add_context_length(1024)
writer.add_embedding_length(768)
writer.add_feed_forward_length(3072)
writer.add_head_count(12)
writer.add_layer_norm_eps(1e-5)
writer.add_file_type(0 if bits == 32 else 7)
writer.add_tokenizer_model("gpt2")
writer.add_tokenizer_pre("gpt-2")
codec = json.loads(Path("models/tokenizer.json").read_text())["model"]
writer.add_token_list(sorted(codec["vocab"], key=codec["vocab"].get))
writer.add_token_merges(codec["merges"])
writer.add_token_types([1] * 50256 + [3])
writer.add_bos_token_id(50256)
writer.add_eos_token_id(50256)
names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.GPT2, 12)


def add(key, rows, cols=None):
    precision, size, crc = struct.unpack("<3I", f.read(12))
    data = np.memmap(path, dtype="u1", mode="r", offset=f.tell(), shape=(size,))
    assert zlib.crc32(data) == crc
    f.seek(size, 1)
    name = names.get_name(key, try_suffixes=(".weight", ".bias"))
    if precision == 32:
        shape = (rows, cols) if cols else (rows,)
        writer.add_tensor(name, data.view("f4").reshape(shape))
    else:
        assert precision == bits == 8
        writer.add_tensor(
            name, data.reshape(rows, cols // 32 * 34), raw_dtype=gguf.GGMLQuantizationType.Q8_0
        )


with path.open("rb") as f:
    assert struct.unpack("<4s6I", f.read(28)) == (b"MINF", 1, 768, 12, 12, 50257, 1024)
    add("wte.weight", 50257, 768)
    add("wpe.weight", 1024, 768)
    for i in range(12):
        for name, n, k in [
            ("ln_1", 768, None),
            ("attn.c_attn", 2304, 768),
            ("attn.c_proj", 768, 768),
            ("ln_2", 768, None),
            ("mlp.c_fc", 3072, 768),
            ("mlp.c_proj", 768, 3072),
        ]:
            prefix = f"h.{i}.{name}."
            add(prefix + "weight", n, k)
            add(prefix + "bias", n)
    add("ln_f.weight", 768)
    add("ln_f.bias", 768)
    assert not f.read(1)
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()
