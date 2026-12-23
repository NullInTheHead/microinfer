# INT4 recovery experiment

The original INT4 export scored 682.1969 perplexity over 4,092 WikiText-2 targets.
The FP32 run scored 28.2157 on the same inputs. Lower is better. This follow-up
keeps the original files, engine and context boundaries fixed. The first four test
windows have already informed development, so they are an exploratory comparison.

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
