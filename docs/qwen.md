# A second decoder family

The second target is [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775).
The [model license](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/LICENSE) is Apache 2.0. The repository contains conversion and inference code. Model files stay under the ignored models directory.

## Recreate the two exports

Use the Python environment from the main README. Run these commands from the repository root. Allow about 3.5 GB for the source and both exports.

```sh
tools/fetch_qwen.sh
python tools/qwen_export.py --bits 32
python tools/qwen_export.py --bits 8
python tests/test_qwen_export.py
```

The downloader checks all six files against pinned SHA-256 values. The converter verifies the configuration, names and shapes, reads at most 1,024 rows per slice and replaces the output only after the final record. No remote model code runs. The FP32 file expands the source BF16 weights exactly. INT8 uses the existing 32-value symmetric blocks with FP16 scales. Norms and biases remain FP32.

## Q2MI version 1

The little-endian header starts with Q2MI, then eight uint32 values. These are the version, model width, query heads, key/value heads, feed-forward width, depth, vocabulary rows and local context capacity. The main configuration uses 896 channels, 14 query heads, two KV heads, 4,864 intermediate channels, 24 layers and 151,936 vocabulary rows. MicroInfer limits the context to 2,048 positions. The pinned configuration defines RMS normalization epsilon 1e-6, split-half rotary embeddings with base 1,000,000 and tied input/output embeddings.

Each tensor uses the existing MINF record format with bit width, byte length and CRC32. The [layout iterator](../tools/qwen_export.py) specifies the order. The vocabulary is stored once. Query, key and value projections each have a bias. The output and three SwiGLU projections have none.

## Verification plan

Before using this decoder as a client backend, compare FP32 with an independent PyTorch implementation on a small fixture and the original checkpoint. Include grouped attention, nonzero rotary positions, cached decode, repeated prompts after reset, context limits and malformed input. Report measured errors and greedy agreement separately for the quantized path. The existing GPT-2 performance tables and accuracy experiments are independent of this study.
