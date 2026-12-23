#!/bin/sh
# Run from repository root after exporting models/{8,32}.minf.
set -eu
mkdir -p scratch
src=scratch/llama
if [ ! -d "$src" ]; then
    git clone --depth 1 -b b5001 https://github.com/ggml-org/llama.cpp.git "$src"
fi
test "$(git -C "$src" rev-parse HEAD)" = 4663bd353c61c1136cd8a97b9908755e4ab30cec
cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_METAL=OFF -DLLAMA_CURL=OFF -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF \
    -DGGML_OPENMP=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build "$src/build" --target llama -j2
libs="$src/build/ggml/src"
c++ -std=c++17 -O3 -I"$src/include" -I"$src/ggml/include" compare/llama_driver.cpp \
    "$src/build/src/libllama.a" "$libs/libggml.a" "$libs/libggml-cpu.a" \
    "$libs/libggml-base.a" -pthread -o scratch/llama_driver
export PYTHONPATH="$src/gguf-py:${PYTHONPATH:-}"
for bits in 32 8; do
    python compare/gguf_export.py "$bits"
done
python compare/measure.py
