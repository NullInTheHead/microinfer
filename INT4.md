# INT4 recovery experiment

**The best mixed model trades 2.48% higher perplexity for a 78.6% smaller checkpoint** compared with C++ FP32 across [all complete WikiText-2 test windows](docs/corpus.md). The original and fitted pure INT4 variants remain unsuitable for general text generation on this checkpoint.

**280 complete windows · 286,440 next-token targets per configuration**

| Implementation | File size (MiB) | Perplexity |
|---|---:|---:|
| PyTorch FP32 | — | 29.9501 |
| C++ FP32 | 474.70 | 29.9511 |
| INT8 | 128.64 | 30.2415 |
| Mixed attention8 | 101.64 | 30.6924 |
| Fitted INT4 | 69.73 | 326.3244 |
| Original INT4 | 69.73 | 758.3114 |

## How the mixed model was chosen

The first four windows informed policy selection. The next eight confirmed the choice on previously unused text. The complete-window table above includes both slices. The disjoint confirmation below is the cleaner test of selection.

Each 32-weight block uses a half-precision scale. The baseline maps its largest
absolute weight to 7. The fitted version compares that choice with scales that can
use the full signed range, including −8. Alternate rounding and least-squares
fitting, retaining the lowest squared error after rounding the scale to FP16.
Better weight reconstruction does not guarantee better token probabilities.

| Policy | Tied embedding | Projection weights |
|---|---|---|
| fit4 | Fitted INT4 | Fitted INT4 |
| embed8 | INT8 | Original INT4 |
| fit4-embed8 | INT8 | Fitted INT4 |
| attention8 | INT8 | INT8 attention, fitted INT4 MLP |
| mlp-output8 | INT8 | INT8 MLP output, fitted INT4 elsewhere |
| mlp8 | INT8 | INT8 MLP, fitted INT4 attention |

All except the first are mixed precision. The same FP32 biases, position embeddings
and normalization parameters are retained in every policy. Report file size alongside
perplexity to expose the storage cost of each exception.

From the repository root after building the engine and exporting the baseline models:

```sh
for policy in fit4 embed8 fit4-embed8 attention8 mlp-output8 mlp8; do
  python tools/int4_study.py "$policy" --offset 0 --count 4
done
```

Choose the policy with the lowest aggregate perplexity across these four windows.
Evaluate it, fit4 and the three baselines on the next eight disjoint windows using
`python tools/int4_study.py POLICY --offset 4 --count 8`. These are 8,184 additional
targets from the same corpus. No retuning on the second slice. Every run prints a
JSON record and uses two threads, tile size 64 and a 1,024-token context.

## Results on GPT-2 small

Lower perplexity is better. The two slices contain different text, so compare
within a column. Dashes indicate runs outside this experiment. The original
four-window baseline measurements are in [the quality log](results/quality.jsonl).

| Policy | MiB | First four windows | Next eight windows |
|---|---:|---:|---:|
| 32 | 474.70 | — | 32.6221 |
| 8 | 128.64 | — | 32.7915 |
| 4 | 69.73 | — | 838.1498 |
| attention8 | 101.64 | 28.7829 | 33.2671 |
| embed8 | 88.14 | 30.8511 | — |
| fit4 | 69.73 | 316.0356 | 345.7064 |
| fit4-embed8 | 88.14 | 30.1049 | — |
| mlp-output8 | 101.64 | 29.9476 | — |
| mlp8 | 115.14 | 29.7932 | — |

The best candidate on the first four windows was **attention8**. On the next
8,184 targets its perplexity was 1.98% above FP32 while its file was 78.6% smaller.
This is mixed precision. It retains INT8 token embeddings and attention weights,
and compresses the MLP projections to four bits.

Fitting scales reduced pure INT4 perplexity from 838.15 to 345.71 on the second
slice. That remains far behind FP32. On the first slice, changing only the tied
embedding and output weights to INT8 helped more than fitting scales alone.
The experiment cannot separate input embedding error from output projection error
because the two matrices share weights. These results cover one model and a small
sample of one corpus. See [the recorded measurements](results/int4-study.jsonl).
