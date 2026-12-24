"""Verify the Q2MI layout without downloading a checkpoint or installing torch."""

import io
import struct
import sys
import unittest
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from export import pack
from qwen_export import TINY, check_config, layout, save, write_record


class ExportTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(73)
        self.data = {k: rng.normal(size=shape).astype("f4") for k, shape in layout(TINY)}

    def test_layout(self):
        for bits in [8, 32]:
            stream = io.BytesIO()
            save(stream, TINY, self.data.__getitem__, bits)
            stream.seek(0)
            self.assertEqual(
                struct.unpack("<4s8I", stream.read(36)), (b"Q2MI", 1, 64, 4, 2, 96, 2, 83, 32)
            )
            self.assertEqual(len(self.data), 26)
            for tensor in self.data.values():
                precision, size, checksum = struct.unpack("<3I", stream.read(12))
                self.assertEqual(precision, bits if tensor.ndim == 2 else 32)
                raw = stream.read(size)
                self.assertEqual(zlib.crc32(raw), checksum)
                self.assertEqual(raw, pack(tensor, precision))
            self.assertFalse(stream.read())

    def test_chunked_vocab(self):
        x = np.random.default_rng(92).normal(size=(2051, 64)).astype("f4")
        stream = io.BytesIO()
        write_record(stream, x, 8)
        stream.seek(0)
        expected = pack(x, 8)
        self.assertEqual(
            struct.unpack("<3I", stream.read(12)), (8, len(expected), zlib.crc32(expected))
        )
        self.assertEqual(stream.read(), expected)

    def test_reject_wrong_config_shape_and_nonfinite(self):
        with self.assertRaisesRegex(ValueError, "model_type"):
            check_config({"model_type": "gpt2"})
        self.data["model.norm.weight"] = np.zeros(32, dtype="f4")
        with self.assertRaisesRegex(ValueError, "dimensions"):
            save(io.BytesIO(), TINY, self.data.__getitem__, 8)
        self.data["model.embed_tokens.weight"][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            save(io.BytesIO(), TINY, self.data.__getitem__, 8)


if __name__ == "__main__":
    unittest.main()
