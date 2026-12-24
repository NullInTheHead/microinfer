"""Cross-compile the tiny fixture and compare Cortex-M4F predictions with the CPU CLI."""

import argparse
import hashlib
import json
import math
import os
import shlex
import struct
import subprocess
import zlib
from pathlib import Path

import unicorn as uc
from elftools.elf.elffile import ELFFile
from unicorn import arm_const as arm

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parent
OUT = ROOT / "build-embedded"
MODEL = ROOT / "tests/tiny.minf"
FLASH = 256 * 1024
RAM = 0x20000000
RAM_BYTES = 64 * 1024
STEPS = 8
PROMPTS = [[2], [1, 3, 4, 5], [64, 60, 2, 9, 3, 45, 66], [(17 * i + 13) % 67 for i in range(89)]]
RECORD = struct.Struct("<67fI")


def fixture():
    # Preserve output-major FP32 payloads verbatim. Strip only the MINF headers.
    layer = [32, 32, 96 * 32, 96, 32 * 32, 32, 32, 32, 128 * 32, 128, 32 * 128, 32]
    sizes = [67 * 32, 96 * 32, *layer, *layer, 32, 32]
    with MODEL.open("rb") as f, (OUT / "weights.f32").open("wb") as out:
        if struct.unpack("<4s6I", f.read(28)) != (b"MINF", 1, 32, 4, 2, 67, 96):
            raise ValueError("Expected the fixed tiny GPT-2 shape")
        for size in sizes:
            bits, length, checksum = struct.unpack("<3I", f.read(12))
            if (bits, length) != (32, size * 4):
                raise ValueError("Unsupported tensor shape or precision")
            data = f.read(length)
            if len(data) != length or zlib.crc32(data) != checksum:
                raise ValueError("Damaged tensor")
            out.write(data)
        if f.read(1):
            raise ValueError("Trailing data in model")
    for prompt in PROMPTS:
        if not 1 <= len(prompt) <= 96 - STEPS + 1 or not all(0 <= t < 67 for t in prompt):
            raise ValueError("Prompt does not fit tiny model")
    prompts = ",\n".join("{" + ",".join(map(str, p)) + "}" for p in PROMPTS)
    lengths = ",".join(str(len(p)) for p in PROMPTS)
    (OUT / "fixture.h").write_text(
        "#include <stdint.h>\n"
        f"enum {{ WEIGHT_BYTES = {4 * sum(sizes)}, CASES = {len(PROMPTS)}, STEPS = {STEPS} }};\n"
        f"static const uint8_t lengths[CASES] = {{{lengths}}};\n"
        f"static const uint8_t prompts[CASES][96] = {{{prompts}}};\n"
    )


def compile_image():
    cc = os.environ.get("CLANG", "clang")
    linker = shlex.split(os.environ.get("LD_LLD", "ld.lld"))
    flags = [
        "--target=arm-none-eabi",
        "-mcpu=cortex-m4",
        "-mthumb",
        "-mfpu=fpv4-sp-d16",
        "-mfloat-abi=hard",
        "-std=c11",
        "-Os",
        "-ffreestanding",
        "-fno-math-errno",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Werror",
    ]
    subprocess.run(
        [cc, *flags, "-I.", "-c", SOURCE / "tiny.c", "-o", "tiny.o"], cwd=OUT, check=True
    )
    subprocess.run(
        [
            *linker,
            "--threads=1",
            "--nmagic",
            "-T",
            SOURCE / "memory.ld",
            "tiny.o",
            "-o",
            "tiny.elf",
        ],
        cwd=OUT,
        check=True,
    )

    return dict(
        compiler=subprocess.check_output([cc, "--version"], text=True).splitlines()[0],
        linker=subprocess.check_output([*linker, "--version"], text=True).splitlines()[0],
        elf_sha256=hashlib.sha256((OUT / "tiny.elf").read_bytes()).hexdigest(),
        weight_bytes=(OUT / "weights.f32").stat().st_size,
    )


def emulate(elf):
    if elf["e_machine"] != "EM_ARM" or elf.elfclass != 32 or not elf.little_endian:
        raise ValueError("Expected ARM little-endian ELF32")
    symbols = {s.name: s["st_value"] for s in elf.get_section_by_name(".symtab").iter_symbols()}
    machine = uc.Uc(uc.UC_ARCH_ARM, uc.UC_MODE_MCLASS | uc.UC_MODE_THUMB)
    machine.ctl_set_cpu_model(arm.UC_CPU_ARM_CORTEX_M4)
    machine.mem_map(0, FLASH, uc.UC_PROT_READ | uc.UC_PROT_EXEC)
    machine.mem_map(RAM, RAM_BYTES, uc.UC_PROT_READ | uc.UC_PROT_WRITE)
    machine.mem_write(RAM, b"\xa5" * RAM_BYTES)
    # Model only the address space used by the CPACR enable write.
    machine.mem_map(0xE000E000, 4096, uc.UC_PROT_READ | uc.UC_PROT_WRITE)
    for section in elf.iter_sections():
        if not section["sh_flags"] & 2 or section["sh_type"] == "SHT_NOBITS":
            continue
        addr = section["sh_addr"]
        if addr + section["sh_size"] > FLASH:
            raise ValueError(f"Unexpected flash section {section.name}")
        machine.mem_write(addr, section.data())
    sp, pc = struct.unpack("<II", machine.mem_read(0, 8))
    if sp != RAM + RAM_BYTES or pc != elf["e_entry"] or not pc & 1:
        raise ValueError("Invalid Cortex-M reset vector")
    machine.reg_write(arm.UC_ARM_REG_SP, sp)
    stop = symbols["finished"] & ~1
    machine.emu_start(pc, stop, timeout=30_000_000, count=100_000_000)
    if machine.reg_read(arm.UC_ARM_REG_PC) != stop:
        raise RuntimeError("Firmware did not reach finished within the emulation limit")
    (cpacr,) = struct.unpack("<I", machine.mem_read(0xE000ED88, 4))
    if (cpacr >> 20) & 15 != 15:
        raise RuntimeError("Missing CP10/11 enable write")
    bss = symbols["bss_end"] - RAM
    guard = symbols["stack_limit"] - symbols["bss_end"]
    if guard <= 0 or machine.mem_read(RAM + bss, guard) != b"\xa5" * guard:
        raise RuntimeError("Static buffer or stack reached the guard area")
    values = machine.mem_read(symbols["predictions"], RECORD.size * STEPS * len(PROMPTS))
    return list(RECORD.iter_unpack(values)), dict(
        flash_bytes=symbols["flash_end"],
        static_ram_bytes=bss,
        stack_reserved_bytes=sp - symbols["stack_limit"],
        guard_bytes=guard,
    )


def desktop(engine, *args, cases):
    return subprocess.check_output(
        [engine, MODEL, *args],
        env=dict(os.environ, THREADS="1", CACHE="1"),
        input="".join(" ".join(map(str, p)) + "\n" for p in cases).encode(),
        timeout=30,
    )


def compare(engine, records):
    sequences = desktop(engine, "generate", str(STEPS), cases=PROMPTS).splitlines()
    expected = [list(map(int, line.split())) for line in sequences]
    prefixes = []
    for prompt, sequence in zip(PROMPTS, expected, strict=True):
        if len(sequence) != STEPS:
            raise ValueError("Incomplete desktop output")
        prefixes.extend(prompt + sequence[:i] for i in range(STEPS))
    traces = desktop(engine, "trace", cases=prefixes)
    offset = 0
    worst = 0.0
    for index, (prefix, record) in enumerate(zip(prefixes, records, strict=True)):
        # Desktop trace includes embeddings and two full hidden states, then final logits.
        offset += 3 * len(prefix) * 32 * 4
        logits = struct.unpack_from("<67f", traces, offset)
        offset += 67 * 4
        if record[-1] != expected[index // STEPS][index % STEPS]:
            raise AssertionError(f"Greedy mismatch on prediction {index}")
        for a, b in zip(logits, record[:-1], strict=True):
            error = abs(a - b)
            if not math.isfinite(error) or error > 1e-4:
                raise AssertionError(f"Logit error {error} on prediction {index}")
            worst = max(worst, error)
    if offset != len(traces):
        raise ValueError("Unexpected desktop trace size")
    return dict(
        prompt_lengths=list(map(len, PROMPTS)),
        generated=expected,
        logits_checked=len(records) * 67,
        max_abs_error=worst,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=ROOT / "build/microinfer")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--check", action="store_true", help="Check fixture invariants against the archived run"
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    fixture()
    build = compile_image()
    with (OUT / "tiny.elf").open("rb") as f:
        records, usage = emulate(ELFFile(f))
    summary = dict(
        core="Cortex-M4F",
        unicorn=uc.__version__,
        model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
        **build,
        **usage,
        **compare(args.engine, records),
    )
    data = json.dumps(summary, indent=2) + "\n"
    print(data, end="")
    if args.check:
        archived = json.loads((SOURCE / "results.json").read_text())
        # Compiler versions affect flash usage, ELF hashes and rounding.
        for key in (
            "model_sha256",
            "weight_bytes",
            "prompt_lengths",
            "generated",
            "logits_checked",
            "static_ram_bytes",
            "stack_reserved_bytes",
            "guard_bytes",
        ):
            if archived[key] != summary[key]:
                raise AssertionError(f"Archived {key} differs from this run")
        if (
            not 0 <= archived["max_abs_error"] <= 1e-4
            or not archived["weight_bytes"] < archived["flash_bytes"] <= FLASH
        ):
            raise AssertionError("Archived metrics outside accepted limits")
    if args.output:
        args.output.write_text(data)


if __name__ == "__main__":
    main()
