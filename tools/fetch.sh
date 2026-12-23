#!/bin/sh
set -eu
mkdir -p models
fetch() {
  path="models/$2"
  if [ ! -e "$path" ]; then
    curl -fLSs --retry 3 "https://huggingface.co/openai-community/gpt2/resolve/main/$1" -o "$path.part"
    echo "$3  $path.part" | shasum -a 256 -c -
    mv "$path.part" "$path"
  else
    echo "$3  $path" | shasum -a 256 -c -
  fi
}
fetch model.safetensors gpt2.safetensors 248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707
fetch tokenizer.json tokenizer.json 8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6
