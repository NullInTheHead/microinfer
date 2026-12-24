# INT4 recovery experiment

**The best mixed model trades 2.48% higher perplexity for a 78.6% smaller checkpoint** compared with C++ FP32 across [all complete WikiText-2 test windows](docs/corpus.md). The original and fitted pure INT4 variants both performed poorly. The [centered follow-up](docs/centered.md) reduced perplexity to 33.7608 on all 280 windows at the same 69.73 MiB size.

**280 complete windows · 286,440 next-token targets per configuration**

| Implementation | File size (MiB) | Perplexity |
|---|---:|---:|
| PyTorch FP32 | — | 29.9501 |
| C++ FP32 | 474.70 | 29.9511 |
| INT8 | 128.64 | 30.2415 |
| Mixed attention8 | 101.64 | 30.6924 |
| Centered INT4 | 69.73 | 33.7608 |
| Fitted INT4 | 69.73 | 326.3244 |
| Original INT4 | 69.73 | 758.3114 |

## Which group is sensitive to four-bit weights?

![Perplexity when one group uses fitted INT4 while others use INT8](results/int4-sensitivity.svg)

On the first four windows the INT8 control scored **28.5251**. Changing only the
tied token table to uncentered fitted INT4 raised perplexity to **306.3037**.
Changing only the MLP projections gave **28.7829**. Changing only attention
projections gave **29.7932**. Biases, position vectors and normalization weights
remain FP32. The tied table participates in both input lookup and output scoring,
so the experiment cannot attribute the loss to one of these uses alone.

The [embedding follow-up](results/embedding-followup.json) repeats the INT8
control and isolates the tied table. The other two rows use the
[original policy study](results/int4-study.jsonl). Policy names describe the
protected group. Thus `attention8` puts the MLP at four bits and `mlp8` puts
attention at four bits. This is a retrospective ablation on the selection slice.
The eight-window confirmation data and policy choice remain unchanged.

After preparing the INT8 checkpoint, reproduce the two new readings with
`python tools/int4_study.py 8` and `python tools/int4_study.py embed4-only`.
To rebuild the graphic from the recorded data run `python tools/sensitivity.py`.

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


## Centering the tied embedding

A single vector accounts for part of the range of the vocabulary weights. Every
input adds a token embedding and a position embedding. Let μ be the mean token
embedding across the vocabulary. Replacing the two tables with `tokens − μ`
and `positions + μ` preserves their sum before quantization. For hidden vector
`h`, every output logit shifts by the same `−h·μ`. Softmax cancels that shift.
The [export tests](tests/export_test.py) check both properties before rounding.

We can therefore remove the shared vector before fitting each INT4 block and
store it implicitly in the existing FP32 position embeddings. This keeps every
projection and the tied token table at four bits with the same scale format.
Both checkpoints are exactly 73,119,676 bytes (69.73 MiB). The engine needs no
new instructions to read the centered model.

| Windows | Fitted INT4 | Centered INT4 |
|---|---:|---:|
| 1–4 | 316.0356 | 31.4383 |
| 5–12 | 345.7064 | 36.6670 |

This is a follow-up ablation on previously evaluated WikiText-2 text.
The second slice shares no windows with the first. On that second slice
the centered export still had 12.40% higher perplexity than FP32 (32.6221).
The two scores cover 12 windows and cannot be compared directly with the
280-window averages above. See the [pilot measurements](results/centered-pilot.json).

```sh
python tools/int4_study.py fit4-centered --offset 0 --count 4
python tools/int4_study.py fit4-centered --offset 4 --count 8
python tools/generate.py "The capital of France is" --weights models/fit4-centered.minf
```

### Independent full-corpus follow-up

The [completed follow-up](docs/centered.md) scored every window with centered weights and reproduced the two pilot scores. The 12.72% increase in perplexity relative to FP32 is larger than the penalty for mixed attention8. The original six-policy evaluation and the centered run used the same binary and token stream.

Run from the repository root after building the default engine and fetching GPT-2.
The worker recomputes every window, including the pilot. Its atomic checkpoint
records the token, executable and weight hashes and each completed loss.
Repeat the second command to resume. It adds at most 280 new windows and
stops scoring when the time budget expires. Use `--count 0` to inspect progress.
A fresh executable or changed weights require a separate `--state` path.

```sh
python tools/int4_study.py fit4-centered --export-only
python tools/centered_eval.py --count 280 --seconds 7200
```

The worker uses two threads and tile size 64. On macOS, `--mac-power` pauses
between windows on battery or below 6 GiB free. An optional `--lock PATH` shares
a POSIX lock with other local jobs. Create `scratch/centered/STOP` to halt after
the current window and remove it to resume.

For the original executable and pilot weights, `python tools/centered_report.py
--render scratch/centered/results.json` verifies all 280 losses and the two
pilot scores before writing `docs/centered.md` and `results/centered.json`.
The original six-policy study remains separate.
