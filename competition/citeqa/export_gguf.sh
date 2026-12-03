#!/usr/bin/env bash
# Convert the merged model to GGUF (bf16, then Q4_K_M, about 2.5 GB) with llama.cpp, for local use on a Mac.
#   bash competition/citeqa/export_gguf.sh <hf-user>/citeqa-qwen3-4b <out-dir>
set -euo pipefail
model="${1:?usage: export_gguf.sh <hub-model-id> <out-dir>}"
out="${2:?usage: export_gguf.sh <hub-model-id> <out-dir>}"
mkdir -p "$out"
tools="$out/llama.cpp"
[ -d "$tools" ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp "$tools"
python3 -m venv "$out/venv" && "$out/venv/bin/pip" install -q -r "$tools/requirements/requirements-convert_hf_to_gguf.txt"
hf download "$model" --local-dir "$out/hf"
"$out/venv/bin/python" "$tools/convert_hf_to_gguf.py" "$out/hf" --outtype bf16 --outfile "$out/citeqa-qwen3-4b-bf16.gguf"
cmake -S "$tools" -B "$tools/build" -DCMAKE_BUILD_TYPE=Release >/dev/null && cmake --build "$tools/build" --target llama-quantize -j >/dev/null
"$tools/build/bin/llama-quantize" "$out/citeqa-qwen3-4b-bf16.gguf" "$out/citeqa-qwen3-4b-Q4_K_M.gguf" Q4_K_M
ls -lh "$out"/*.gguf
