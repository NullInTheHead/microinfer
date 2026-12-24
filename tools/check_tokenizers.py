"""Verify native BPE against the pinned Hugging Face tokenizers on WikiText-2 and edge cases."""

import argparse
import hashlib
import json
import random
import tempfile
from pathlib import Path
from subprocess import check_output
from urllib.request import urlretrieve

import pyarrow.parquet as pq
import tokenizers

DATA = Path("models/test.parquet")
CHECKSUM = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
CONFIGS = {"gpt2": Path("models/tokenizer.json"), "qwen": Path("models/qwen/tokenizer.json")}


ASSETS = {
    DATA: (
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
        "wikitext-2-raw-v1/test-00000-of-00001.parquet",
        CHECKSUM,
    ),
    CONFIGS["gpt2"]: (
        "https://huggingface.co/openai-community/gpt2/resolve/main/tokenizer.json",
        "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
    ),
    CONFIGS["qwen"]: (
        "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/"
        "7ae557604adf67be50417f59c2c2f167def9a775/tokenizer.json",
        "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    ),
}


def verify_assets(fetch):
    for path, (url, expected) in ASSETS.items():
        if fetch and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as root:
                tmp = Path(root) / path.name
                urlretrieve(url, tmp)
                if hashlib.sha256(tmp.read_bytes()).hexdigest() != expected:
                    raise ValueError(f"Checksum mismatch downloading {path}")
                tmp.replace(path)
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Use --fetch to retrieve it")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected checksum for {path}")


def examples():
    # Include whitespace boundaries, NFC composition, unpaired byte tokens and ChatML.
    yield from (
        "",
        " ",
        "\t  one  \n\n  two \r\n",
        "we're WE'RE they'll 'D she'd I'm",
        "a\u00a0b\v\u2028\u2009foo\t",
        "\x00\n\x00",
        "".join(map(chr, range(128))),
        "नमस्ते दुनिया • മലയാളം • தமிழ் • ಕನ್ನಡ",
        "বাংলা हिन्दी १२३४५৬",
        "東京で会いましょう。北京欢迎你",
        "السّلام عليكم، للعربية! שלום",
        "한국어 한글 한",
        "e\u0301 é I\u0307 ß",
        "👩🏽‍💻 🏳️‍🌈 🇮🇳 1️⃣ 🧑‍🚀",
        "def f(a: int):\n    return f'{a:03d}'",
        "₹1,23,456.78 – €12.00 ٣٤.٥",
        "a" * 4096,
        " " * 1024 + "word",
        "<|endoftext|><|endoftext|>",
        "<|im_start|>user\nWrite JSON.<|im_end|>\n<|im_start|>assistant\n",
        "<tool_call>{}</tool_call><|fim_prefix|>",
    )
    rng = random.Random(42)
    alphabet = "abc XYZ0123'e\u0301東京𠮷٠μß👩\u200d💻.?!#\n\r\t क\u093fمُ\u00a0"
    for _ in range(1024):
        yield "".join(rng.choices(alphabet, k=rng.randrange(1, 100)))


def invoke(exe, config, mode, lines):
    payload = "".join(line + "\n" for line in lines)
    result = check_output([exe, config, mode], input=payload, text=True, timeout=180)
    records = result.splitlines()
    if len(records) != len(lines):
        raise ValueError(f"Expected {len(lines)} responses, received {len(records)}")
    return records


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def compare(exe, config, reference, cases):
    inputs = [s.encode().hex() for s in cases]
    native = invoke(exe, config, "encode-hex", inputs)
    output = invoke(exe, config, "decode-hex", native)
    count = 0
    for i, (text, tokens, decoded) in enumerate(zip(cases, native, output, strict=True)):
        expected = reference.encode(text, add_special_tokens=False).ids
        ids = list(map(int, tokens.split()))
        if ids != expected:
            raise ValueError(f"Unexpected IDs at record {i}: {ids[:20]} vs {expected[:20]}")
        expected_bytes = reference.decode(expected, skip_special_tokens=False).encode()
        if bytes.fromhex(decoded) != expected_bytes:
            raise ValueError(f"Unexpected decoded text at record {i}")
        count += len(ids)
    return {
        "records": len(cases),
        "tokens": count,
        "inputs": digest("\n".join(inputs)),
        "ids": digest("\n".join(native)),
        "decoded": digest("\n".join(output)),
    }


def byte_inverse():
    direct = [*range(33, 127), *range(161, 173), *range(174, 256)]
    escaped = [i for i in range(256) if i not in direct]
    return {chr(i): i for i in direct} | {chr(256 + j): b for j, b in enumerate(escaped)}


def check_vocabulary(exe, config, reference):
    # Some individual tokens end inside a UTF-8 character. Compare raw bytes before decoding.
    size = reference.get_vocab_size()
    alphabet = byte_inverse()
    records = invoke(exe, config, "decode-hex", list(map(str, range(size))))
    for i, line in enumerate(records):
        expected = bytes(alphabet[c] for c in reference.id_to_token(i))
        if bytes.fromhex(line) != expected:
            raise ValueError(f"Unexpected bytes for vocabulary ID {i}")
    return size


def check(exe):
    corpus = pq.read_table(DATA, columns=["text"], use_threads=False)["text"].to_pylist()
    edges = list(examples())
    result = {"reference": tokenizers.__version__, "test_sha256": CHECKSUM}
    for name, config in CONFIGS.items():
        oracle = tokenizers.Tokenizer.from_file(str(config))
        item = {
            "tokenizer_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
            "vocabulary": check_vocabulary(exe, config, oracle),
            "corpus": compare(exe, config, oracle, corpus),
            "edges": compare(exe, config, oracle, edges),
        }
        if name == "gpt2":
            with tempfile.TemporaryDirectory() as tmp:
                oracle.model.save(tmp)
                for key, cases in (("corpus", corpus), ("edges", edges)):
                    if compare(exe, Path(tmp), oracle, cases) != item[key]:
                        raise ValueError("The split vocab.json and merges.txt files differ")
            item["split_files_match"] = True
        result[name] = item
        print(name, item, flush=True)
    return json.dumps(result, indent=2) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=Path("build-text/tokenize"))
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--fetch", action="store_true", help="Download missing tokenizer and text files"
    )
    parser.add_argument("--check", action="store_true", help="Compare with results/tokenizers.json")
    args = parser.parse_args()
    verify_assets(args.fetch)
    rendered = check(args.exe)
    if args.check and rendered != Path("results/tokenizers.json").read_text():
        raise ValueError("Run differs from the published tokenizers version or fingerprints")
    if args.output:
        args.output.write_text(rendered)
