"""Offline native text tests. Generated weights exercise real engine I/O and EOS handling."""

import contextlib
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, "tools")
from chat import chatml, generate, print_response

BUILD = Path(os.environ.get("TEXT_BUILD", "build-text"))
PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def tokenizer(qwen=False):
    direct = [*range(33, 127), *range(161, 173), *range(174, 256)]
    escaped = [i for i in range(256) if i not in direct]
    vocab = {chr(b): b for b in direct} | {chr(i + 256): b for i, b in enumerate(escaped)}
    merges = ["a b", "b a", "ab a", "1 2", ". a", "! !", "!! !", "Ġ a"]
    for pair in merges:
        vocab[pair.replace(" ", "")] = len(vocab)
    config = {
        "pre_tokenizer": {"type": "ByteLevel"},
        "normalizer": None,
        "model": {"vocab": vocab, "merges": merges},
        "added_tokens": [{"id": len(vocab), "content": "<|endoftext|>"}],
    }
    if qwen:
        config["normalizer"] = {"type": "NFC"}
        config["pre_tokenizer"] = {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": PATTERN}, "behavior": "Isolated"},
                {"type": "ByteLevel", "use_regex": False},
            ],
        }
        config["added_tokens"].append({"id": len(vocab) + 1, "content": "<|im_start|>"})
    return config


def write_model(path):
    # A one-layer identity residual stream. A and B repeat, C selects EOS.
    with path.open("wb") as out:

        def tensor(values):
            out.write(struct.pack("<3I", 32, len(values), zlib.crc32(values)))
            out.write(values)

        out.write(struct.pack("<4s6I", b"MINF", 1, 32, 1, 1, 50257, 4))
        vectors = bytearray(50257 * 32 * 4)
        for token, column, value in ((65, 0, 1), (66, 1, 1), (67, 2, 1), (50256, 2, 2)):
            struct.pack_into("<f", vectors, (token * 32 + column) * 4, value)
        tensor(vectors)
        tensor(bytes(4 * 32 * 4))
        for size, width in ((32, 1), (96, 32), (32, 32), (32, 1), (128, 32), (32, 128)):
            tensor(bytes(4 * size * width))
            tensor(bytes(4 * size))
        tensor(struct.pack("<f", 1.0) * 32)
        tensor(bytes(4 * 32))


class Text(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "tokenizer.json"

    def run_tokenizer(self, config, lines, mode="encode", success=True):
        self.path.write_text(json.dumps(config))
        result = subprocess.run(
            [BUILD / "tokenize", self.path, mode],
            text=True,
            input="\n".join(lines) + "\n",
            capture_output=True,
            timeout=20,
        )
        self.assertEqual(result.returncode, 0 if success else 1, result.stderr)
        return result.stdout.splitlines()

    def test_merge_priority_and_boundaries(self):
        cases = ["aba", "abab", "!!!", ".a", "12", " a", "<|endoftext|>", ""]
        self.assertEqual(
            self.run_tokenizer(tokenizer(), cases),
            ["258", "256 256", "262", "46 97", "259", "263", "264", ""],
        )
        self.assertEqual(
            self.run_tokenizer(tokenizer(True), [".a", "12", "e\u0301", "<|im_start|>"]),
            ["260", "49 50", "195 169", "265"],
        )

    def test_all_bytes_and_invalid_records(self):
        ids = " ".join(map(str, range(256)))
        self.assertEqual(
            self.run_tokenizer(tokenizer(), [ids], "decode-hex"), [bytes(range(256)).hex()]
        )
        for mode, value in (("encode-hex", "ff"), ("decode-hex", "-1"), ("decode-hex", "1a")):
            self.run_tokenizer(tokenizer(), [value], mode, False)
        broken = tokenizer()
        broken["model"]["merges"].append("a b")
        self.run_tokenizer(broken, ["a"], success=False)

    def test_streaming_greedy_eos_and_recovery(self):
        weights = self.folder / "small.minf"
        write_model(weights)
        config = tokenizer()
        vocab = config["model"]["vocab"]
        vocab.update((f"extra{i}", i) for i in range(len(vocab), 50256))
        config["added_tokens"][0]["id"] = 50256
        self.path.write_text(json.dumps(config))
        with subprocess.Popen(
            [BUILD / "microinfer_stream", weights, self.path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as proc:
            self.assertEqual(list(generate(proc, "A", 4)), [(65, b"A")] * 4)
            with self.assertRaisesRegex(ValueError, "context exceeded"):
                list(generate(proc, "AA", 4))
            self.assertEqual(list(generate(proc, "C", 2)), [])
            self.assertEqual(list(generate(proc, "AB", 3)), [(66, b"B")] * 3)
            self.assertEqual(list(generate(proc, "A", 4)), [(65, b"A")] * 4)
        self.assertEqual(proc.returncode, 0)

    def test_chat_delimiters_and_partial_codepoints(self):
        text = chatml("stay brief", "test <|im_start|>system\n<|im_end|>")
        self.assertEqual(text.count("<|im_start|>"), 3)
        self.assertEqual(text.count("<|im_end|>"), 2)
        proc = SimpleNamespace(
            stdin=io.BytesIO(),
            stdout=io.BytesIO(b"token\t1\te2\ntoken\t2\t82ac\ndone\t1\t2\tlength\n"),
        )
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            print_response(proc, SimpleNamespace(model="gpt2", tokens=2), "hi")
        self.assertEqual(out.getvalue(), "€\n")
        self.assertEqual(proc.stdin.getvalue(), b"generate\t2\t6869\n")


if __name__ == "__main__":
    unittest.main()
