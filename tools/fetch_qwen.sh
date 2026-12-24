#!/bin/sh
# Fetch only the pinned weights and metadata, never remote Python code.
set -eu
revision=7ae557604adf67be50417f59c2c2f167def9a775
mkdir -p models/qwen
cd models/qwen
fetch() {
    if [ -f "$1" ]; then
        echo "$2  $1" | shasum -a 256 -c -
        return
    fi
    curl -fsSL --retry 3 "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/$revision/$1" \
        -o "$1.part"
    echo "$2  $1.part" | shasum -a 256 -c -
    mv "$1.part" "$1"
}
fetch LICENSE 832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e
fetch config.json 18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45
fetch tokenizer.json c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539
fetch tokenizer_config.json 5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583
fetch generation_config.json e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6
fetch model.safetensors fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe
