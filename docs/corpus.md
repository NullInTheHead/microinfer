# WikiText-2 quality across matched windows

**Partial prefix** · 256/280 windows · 261,888 next-token targets per policy.

| Model | Perplexity | Ratio to C++ FP32 |
|---|---:|---:|
| PyTorch FP32 | 29.8868 | 0.99997 |
| C++ FP32 | 29.8877 | 1.00000 |
| INT8 | 30.1772 | 1.00968 |
| Original INT4 | 758.6139 | 25.38212 |
| Fitted INT4 | 323.0081 | 10.80738 |
| Mixed attention8 | 30.6314 | 1.02488 |

Lower perplexity is better. Each row uses the same contiguous prefix of complete, non-overlapping 1,024-token windows from the WikiText-2 raw test split. The engine resets between windows. Each window contributes 1,023 targets. The short trailing fragment and transitions across boundaries are excluded.

For every eight windows the runner records the sum of negative log likelihoods. The table exponentiates the total loss divided by the total number of scored tokens. Mixed attention8 keeps embeddings and attention projections at eight bits. The fitted and mixed policies were explored on early windows that are included here. Use the separate [confirmation experiment](../INT4.md) for a disjoint comparison.

Run `THREADS=2 TILE=64 python tools/ppl.py --windows 256 --models torch 32 8 4 fit4 attention8` with the exported weights. Use `python tools/corpus_report.py --check` to verify the table offline.

[Recorded losses and model fingerprints](../results/corpus.json)
