# How summation order affects GPT-2 parity

MicroInfer's default CPU path matches all 400 greedy tokens from PyTorch on the eight fixed prompts. It misses a stricter comparison of the hidden states. A separate diagnostic target, `parity_fp32`, tests how much of the discrepancy comes from the order of floating-point operations. The model weights, prompts, reference implementation and absolute tolerance of 0.001 are unchanged.

## Reproduce

After following the model export instructions in the [README](../README.md), run the commands below from the repository root.

```sh
cmake -S . -B build-parity -DBUILD_PARITY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-parity
ctest --test-dir build-parity --output-on-failure
ENGINE=build-parity/parity_fp32 python tools/verify.py --tiny --strict
THREADS=2 ENGINE=build-parity/parity_fp32 python tools/verify.py --output build-parity/check.json
python tools/verify.py --audit build-parity/check.json --strict
```

The last command intentionally enforces the original threshold. It exits nonzero on this M3 run because one prompt still misses it. The default `microinfer` remains the executable used in the performance report. The ordered path is intended for numerical analysis with the FP32 export.

## Earliest discrepancy

The embeddings agree exactly on all eight prompts. For the five-token prompt, the maximum absolute difference after the first LayerNorm was approximately 1.19 × 10⁻⁷. Feeding exactly the same normalized PyTorch inputs into the first QKV projection isolated a second difference. The default NEON dot product differed from PyTorch by up to 5.25 × 10⁻⁶. A diagnostic multiplication with the original input-major layout and the bias already in the accumulator matched the first QKV output exactly.

In the default engine, seven prompts first exceeded 0.001 after transformer block three. The largest difference in each of those seven traces occurred at the first position, channel 447, a high-magnitude residual channel. Simply accumulating dot products in double precision still left seven prompts over the threshold. Matching the sequence of arithmetic operations matters when comparing to another FP32 implementation.

## Ordered implementation

- Use four interleaved Welford accumulators with a 16-element leaf and a pairwise merge tree to compute the mean and variance. The design follows the reduction strategy used by PyTorch's [CPU moments implementation](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cpu/moments_utils.h).
- For biased projections, start each output at the bias and apply fused multiply-add in ascending input-channel order. Prefill processes multiple prompt positions together, preserving the reduction order for each. Decode follows the same order for one position.
- Let explicit fused multiply-add calls control contraction. Leave the attention implementation, GELU, tied vocabulary projection and comparison thresholds unchanged.

All model arithmetic remains in C++. The ordered target uses no external linear algebra library or PyTorch runtime. Its tests check the variance calculation against a double-precision calculation and require identical batched and single-row projections at tile boundaries.

## Measured trade-off

Both the [original run](../results/parity.json) and [ordered run](ordered-fp32.json) match all eight 50-token greedy continuations on the same Apple M3. The largest differences below use the maximum across every prompt.

| Measure | Default | Ordered |
|---|---:|---:|
| Prompts meeting the hidden-state target | 1/8 | 7/8 |
| Largest absolute hidden-state error | 0.005066 | 0.001877 |
| Largest absolute final-position logit error | 0.000088 | 0.000107 |

The ordered path improves hidden-state agreement while slightly raising worst-case logit error. It clears all seven block-three crossings. The remaining miss occurs after block 12 on the 209-token prompt, at zero-based position 26, channel 36. The worst discrepancy through block 11 for that prompt is only 0.000229. A next investigation would separate its final attention and MLP residual updates.

These prompts served as diagnostics during development. Results describe the measured CPU and reference build. They do not guarantee identical behavior on other machines or inputs.
