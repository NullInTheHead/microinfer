# WikiText-2 quality across matched windows

**All complete windows** · 280/280 windows · 286,440 next-token targets per policy.

| Model | Perplexity | Ratio to C++ FP32 |
|---|---:|---:|
| PyTorch FP32 | 29.9501 | 0.99997 |
| C++ FP32 | 29.9511 | 1.00000 |
| INT8 | 30.2415 | 1.00970 |
| Original INT4 | 758.3114 | 25.31835 |
| Fitted INT4 | 326.3244 | 10.89525 |
| Mixed attention8 | 30.6924 | 1.02475 |

Lower perplexity is better. Each row uses the same contiguous prefix of complete, non-overlapping 1,024-token windows from the WikiText-2 raw test split. The engine resets between windows. Each window contributes 1,023 targets. The short trailing fragment and transitions across boundaries are excluded.

For every eight windows the runner records the sum of negative log likelihoods. The table exponentiates the total loss divided by the total number of scored tokens. Mixed attention8 keeps embeddings and attention projections at eight bits. The fitted and mixed policies were explored on early windows that are included here. Use the separate [confirmation experiment](../INT4.md) for a disjoint comparison.

Run `THREADS=2 TILE=64 python tools/ppl.py --windows 280 --models torch 32 8 4 fit4 attention8` with the exported weights. Use `python tools/corpus_report.py --check` to verify the table offline.

[Recorded losses and model fingerprints](../results/corpus.json)
