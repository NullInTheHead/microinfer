#!/bin/sh
set -eu
src=scratch/llama
libs="$src/build/ggml/src"
out=scratch/matched
mkdir -p "$out"
case "$(uname -m)" in
    arm64|aarch64) native=-mcpu=native ;;
    *) native=-march=native ;;
esac
c++ -std=c++17 -O3 "$native" -Wall -Wextra -Wpedantic -Werror -Isrc \
    compare/replay.cpp -pthread -lz -o "$out/microinfer"
c++ -std=c++17 -O3 "$native" -Wall -Wextra -Wpedantic -Werror \
    -DUSE_LLAMA -isystem "$src/include" -isystem "$src/ggml/include" compare/replay.cpp \
    "$src/build/src/libllama.a" "$libs/libggml.a" "$libs/libggml-cpu.a" \
    "$libs/libggml-base.a" -pthread -o "$out/llama"
