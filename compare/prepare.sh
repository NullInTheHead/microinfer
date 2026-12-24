#!/bin/sh
# From the repository root with models/32.minf and models/tokenizer.json ready.
set -eu
src=scratch/llama
out=scratch/matched
mkdir -p "$out"
if [ ! -d "$src" ]; then
    git clone --depth 1 -b b5001 https://github.com/ggml-org/llama.cpp.git "$src"
fi
test "$(git -C "$src" rev-parse HEAD)" = 4663bd353c61c1136cd8a97b9908755e4ab30cec
cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
    -DGGML_METAL=OFF -DLLAMA_CURL=OFF -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF \
    -DGGML_OPENMP=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build "$src/build" --target llama-quantize -j2
export PYTHONPATH="$src/gguf-py:${PYTHONPATH:-}"
python compare/gguf_export.py 32
for type in Q4_0 Q8_0 F16; do
    "$src/build/bin/llama-quantize" --pure scratch/32.gguf "$out/$type.gguf" "$type" 2
done
python compare/import_quantized.py
