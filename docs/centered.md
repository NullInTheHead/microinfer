# Centered INT4 on GPT-2 small

**280/280 windows, 286440 targets, perplexity 33.760787**

The 69.73 MiB centered export changes perplexity by +12.72% relative to C++ FP32.
All runs used the same token windows and CPU executable with two threads and tile size 64.

| Policy | Perplexity |
|---|---:|
| FP32 | 29.9511 |
| INT8 | 30.2415 |
| Mixed attention8 | 30.6924 |
| Fitted INT4 | 326.3244 |
| Centered INT4 | 33.7608 |

Each 1,024-token window starts with an empty cache. Perplexity is the exponential
of total negative log likelihood divided by the total number of targets.
The 12 pilot windows are included and both pilot scores reproduced.
This follow-up reuses the test split from the [six-policy comparison](corpus.md).

See [method and commands](../INT4.md#centering-the-tied-embedding) and
[per-window losses](../results/centered.json).
