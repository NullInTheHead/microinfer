# Tiny GPT-2 on an emulated Cortex-M4F

The [freestanding C program](tiny.c) runs a complete two-layer GPT-2 forward pass
and greedy decoding from a reset vector. It uses the same [random test
fixture](../tests/tiny.minf) as the [desktop engine](../README.md). Its 30,688
FP32 parameters are useful for testing numerical correctness on a small target.
The fixture has a 67-token vocabulary and has never been trained to write text.

In the [recorded run](results.json), the emulated CPU and desktop C++ engine
agreed on **32 of 32 greedy IDs**. Across **2,144 logits** the largest absolute
difference was **5.07 × 10⁻⁷**. The longest prompt starts with 89 tokens.
Seven additional inputs fill the 96-position cache, and the last prediction
uses that final position.

## Reproduce from the repository root

Use Python 3.11, CMake, a desktop C++ compiler, Clang with Arm support and LLD.
On Ubuntu the cross-compilation packages are `clang` and `lld`.

```sh
python3 -m venv build-embedded/venv
. build-embedded/venv/bin/activate
python -m pip install --only-binary=:all: -r embedded/requirements.txt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target microinfer --parallel 1
python embedded/verify.py --check
```

The command prints a fresh JSON summary. Add `--output build-embedded/run.json`
to keep a local copy. The generated ELF is `build-embedded/tiny.elf`.
Set `CLANG` or `LD_LLD` to override tool discovery. The archived run used
Apple Clang 15 and `LD_LLD="zig ld.lld"` from Zig 0.13. Different compilers
can change the ELF hash, flash size and rounding.

## How the check works

1. [The harness](verify.py) validates the model shape, FP32 tensor lengths and
   CRCs. It embeds the unchanged weights and four prompts into the Arm image.
2. Unicorn executes Thumb instructions with the Cortex-M4 CPU model, starting
   with the stack pointer and reset handler read from the image. Initialization
   enables the FPU and zeros static RAM. The firmware uses a fixed KV cache,
   causal attention, layer normalization and tanh-approximate GELU. A polynomial
   exponential on nonpositive inputs keeps softmax and GELU independent of libm.
3. At `finished`, the harness reads the output buffer from emulated SRAM.
   It asks the host engine to generate eight tokens per prompt and obtains a
   fresh logit vector for every prefix through the host's `trace` command.
   Any ID mismatch, nonfinite value or absolute error above 0.0001 fails.
4. `--check` also compares the model hash, generated sequences, case sizes and
   RAM layout with the archived run. [CI](../.github/workflows/embedded.yml)
   repeats the cross-build and emulation on Linux.

## Memory budget

The [linker script](memory.ld) reserves 256 KiB of flash at address zero and
64 KiB of SRAM at `0x20000000`. The recorded image uses 125,076 bytes of
flash, including 122,752 bytes of weights.

| SRAM allocation | Bytes |
| --- | ---: |
| Two layers of keys and values | 49,152 |
| Workspace | 1,664 |
| Saved logits and token IDs for verification | 8,704 |
| Stack reservation | 4,096 |
| Untouched guard between static buffers and stack | 1,920 |
| **Total** | **65,536** |

The firmware uses no heap, OS, external files or host callbacks. The test
prefills SRAM with a sentinel and checks the guard after execution. This checks
the four tested paths only. The stack reservation is a budget. We did not measure the
peak. The emulator stops after 100 million instructions or 30 seconds.

This is a CPU emulation test. The harness maps one extra page for the FPU
access-control write and checks its value. It does not simulate board
peripherals, interrupts or clock timing. Physical board bring-up, latency
and power consumption remain untested.
