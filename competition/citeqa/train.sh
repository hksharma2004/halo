#!/usr/bin/env bash
# Retrains the submitted model from the public datasets on one H100, inside the Halo image, from the repo root:
#   bash competition/citeqa/train.sh [output dir]
# 1. LoRA SFT of Qwen3-4B-Instruct-2507 on hksharma2004/citeqa-sft, merged into a full model.
# 2. Offline GRPO (LoRA) on that model with hksharma2004/citeqa-grpo-h1-wc: hard prompts the SFT model got wrong
#    at least sometimes, rewarded by the citation verifier plus 0.5 x the White Circle policy score.
# 3. The GRPO adapter merged into <output dir>/citeqa-qwen3-4b-grpo-h1-wc. About 25 + 15 minutes of training.
set -euo pipefail

out="${1:-/tmp/citeqa-train}"
configs=competition/citeqa/configs
mkdir -p "$out"

# Halo saves the final adapter in the output directory or, with save_strategy: steps, under its last checkpoint.
final_adapter() {
    if [ -f "$1/adapter_config.json" ]; then
        echo "$1"
    else
        dirname "$(ls -d "$1"/checkpoint-*/adapter_config.json | sort -V | tail -1)"
    fi
}

sed "s#HF_USER#hksharma2004#" "$configs/sft-lora.yaml" > "$out/sft.yaml"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python scripts/training/sft.py "$out/sft.yaml" --output_dir="$out/sft-lora" --report_to=none
python scripts/after_training/merge_peft_adapters.py \
    --adapter_dir "$(final_adapter "$out/sft-lora")" --output_dir "$out/citeqa-qwen3-4b-sft"

sed -e "s#^model_name_or_path: MODEL#model_name_or_path: $out/citeqa-qwen3-4b-sft#" \
    -e "s#^dataset: DATASET@train#dataset: hksharma2004/citeqa-grpo-h1-wc@train#" \
    "$configs/offline-grpo-lora.yaml" > "$out/grpo.yaml"
python scripts/training/grpo/offline.py "$out/grpo.yaml" --output_dir="$out/grpo-lora" --report_to=none
python scripts/after_training/merge_peft_adapters.py \
    --adapter_dir "$(final_adapter "$out/grpo-lora")" --output_dir "$out/citeqa-qwen3-4b-grpo-h1-wc"
