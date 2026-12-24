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

## Results on eight prompts

The [published comparison](../results/qwen.json) includes 271 input positions. Both C++ variants reproduced the greedy continuation for every reference prompt. Two continuations stopped early. The 85 comparisons include the two end tokens suppressed by the interactive stream.

| C++ export | Size in bytes | Exact prompts | Matching IDs | Largest absolute hidden error | Largest logit error |
|---|---:|---:|---:|---:|---:|
| FP32 | 1,976,134,588 | 8/8 | 85/85 | 0.002426 | 0.000129 |
| INT8 | 525,123,516 | 8/8 | 85/85 | 7.729279 | 0.443801 |

A greedy token depends on the highest score. Other scores can change substantially without displacing that maximum. FP32 exceeded the 0.001 hidden-state tolerance used in the GPT-2 study. The INT8 score deviations are larger still. These short probes test implementation behavior. They cannot establish instruction-following quality, correctness on invoices, or corpus-level accuracy.

## Measurement design

- The [reference](../tools/qwen_reference.py) uses Transformers 4.57.6 and PyTorch 2.15.0 on an Apple M3 CPU, with two threads, eager attention, FP32 weights loaded directly from the pinned BF16 checkpoint and the original chat template. Prompt token IDs include the system message. Greedy selection uses raw logits, up to 12 steps per prompt or the first end token. Sampling and repetition penalties are off.
- The C++ build used [7343d9a](https://github.com/NullInTheHead/microinfer/commit/7343d9a) with two threads. The checker compares all prompt positions in the 24 block inputs and final normalized output, then 151,936 final-position logits per prompt. Each later ID uses the implementation’s own cached continuation. Numerical errors refer to prefill. Counts compare generated IDs through the reference stop position.
- The native text stream received the same chat prompts and emitted 83 IDs in each precision. It suppresses stop tokens and excludes vocabulary padding. Both streams agreed with their numerical drivers through their respective stop positions. The [tiny-model test](../tests/test_qwen.py) independently expands KV heads in NumPy, rotates complex pairs, applies a dense causal mask and tests incremental decoding, reset, corruption and bounds.

## Repeat the checks

For a saved-results check, run `python tools/qwen_audit.py`. This verifies the recorded counts, stream framing, numerical summaries and stop positions. The full hidden tensors are not in Git. To recompute them, first build the native text targets and both exports. Run each phase from the repository root. The two commands below load the reference and C++ models in separate processes to limit memory pressure.

```sh
python -m pip install transformers==4.57.6
python tools/qwen_reference.py
python tools/qwen_check.py --build build
```

The candidate result is written to `scratch/qwen-ref/candidate.json`. Use `--reuse` to compare stored local traces again. Each source, export and executable has a saved digest. Numerical results may vary across CPUs, toolchains and framework versions.
