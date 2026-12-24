# How summation order affects GPT-2 parity

**The Arm FP32 build passed the original 0.001 hidden-state check on all eight prompts.** The default CPU build and the two diagnostic builds all matched 400 greedy tokens from PyTorch. The model weights, prompts, reference and tolerance stayed fixed across the three runs.

## Reproduce on AArch64

Follow the model export instructions in the [README](../README.md). From the repository root, build the optional target and compare against PyTorch.

```sh
tools/build_arm_parity.sh
export THREADS=2 ENGINE=build-parity-arm/parity_arm
python tests/test_cli.py
python tools/verify.py --tiny --strict
python tools/verify.py --strict --output build-parity-arm/check.json
python tools/generate.py --engine "$ENGINE" "The capital of France is" --tokens 12
```

The script downloads and statically links [SLEEF 3.8](https://github.com/shibatch/sleef/tree/5a1d179df9cf652951b59010a2d2075372d67f68) for vector math. The engine runs without PyTorch. The reference used PyTorch 2.15.0 on CPU, two threads and the same 12-layer GPT-2 small checkpoint on an Apple M3 with AppleClang 15. Each prompt contributes an embedding trace and 12 residual streams across **all prompt positions**, plus final-position logits and 50 greedy token IDs. The strict flag applies to the hidden states. The independent logit guard stays at 0.01.

To audit the published numbers without loading GPT-2, run `python tests/check_parity.py`. CI checks the published results and exercises the Arm executable on a tiny fixture. Rerun the full command above to test a new machine or reference version.

## Reproduce the earlier portable experiment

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

All model arithmetic remains in C++. The portable ordered target uses no external linear algebra library or PyTorch runtime. Its tests check the variance calculation against a double-precision calculation and require identical batched and single-row projections at tile boundaries.

## What changed on Arm

The portable ordered path cleared seven block-three crossings, but it missed the final residual update of the 209-token prompt at position 26, channel 36. The error through block 11 on that prompt was at most 0.000229. I compared individual operators with the same inputs to identify small discrepancies that could compound across blocks.

- **Layer normalization** rounds the mean update during the vector merges and uses a fused update in the final scalar reduction.
- **GELU** computes the cube before multiplying by its coefficient. Four-channel groups use SLEEF’s vector `tanh`.
- **Attention** forms each dot product in channel order, accumulates unnormalized weighted values and divides once. The denominator uses four partial sums. Complete groups use the exponential polynomial coefficients from [Arm Optimized Routines](https://github.com/ARM-software/optimized-routines/blob/master/math/aarch64/advsimd/expf.c) as used by [PyTorch’s NEON implementation](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/cpu/vec/vec128/vec128_float_neon.h). Incomplete groups use SLEEF. Extreme arguments to the polynomial fall back to the standard exponential.

## Measured trade-off

The maxima below come from the [default](../results/parity.json), [portable ordered](ordered-fp32.json) and [Arm ordered](arm-fp32.json) runs.

| Measure | Default | Ordered | Arm ordered |
|---|---:|---:|---:|
| Prompts meeting the hidden-state target | 1/8 | 7/8 | 8/8 |
| Largest absolute hidden-state error | 0.005066 | 0.001877 | 0.000671 |
| Largest absolute final-position logit error | 0.000088 | 0.000107 | 0.000229 |

The Arm path reduced the worst hidden error on the longest prompt to 0.000259. Its worst logit error increased, despite unchanged greedy tokens. It adds a dependency and constrains reduction order. All performance and corpus scores describe the default executable. These eight prompts helped diagnose the discrepancies during development, so the result describes this suite and cannot guarantee agreement for other inputs or platforms.
