---
base_model: Qwen/Qwen3-4B-Instruct-2507
license: apache-2.0
language: [en]
library_name: transformers
pipeline_tag: text-generation
tags: [citations, grounded-qa, rag, sft, halo, white-circle-halo-competition]
datasets: [hksharma2004/citeqa-sft, hksharma2004/citeqa-eval]
---

# citeqa-qwen3-4b-sft

Made for the White Circle Halo Competition: the first training stage of
[citeqa-qwen3-4b-grpo-h1-wc](https://huggingface.co/hksharma2004/citeqa-qwen3-4b-grpo-h1-wc), the submitted model.
It is Qwen3-4B-Instruct-2507 after LoRA SFT with [Halo](https://github.com/whitecircle/halo), merged into full
weights. It answers only from the document sections it is given, ends each claim with a quote copied word for
word from its section, and replies exactly `Not found in the provided documents.` when no section holds the
answer. The prompt format is on the submitted model's card.

It was trained on [citeqa-sft](https://huggingface.co/datasets/hksharma2004/citeqa-sft) with LoRA rank 64 on
every attention and MLP projection, 2 epochs, learning rate 1e-4, on one H100 on Modal. The offline GRPO stage
starts from this model, and the answers in its GRPO datasets were sampled from it.

The writeup, with real examples and a quote checker you can try: [hksharma2004/citeqa](https://huggingface.co/spaces/hksharma2004/citeqa).

## Results

108 held-out questions from 41 documents no training row came from (`hksharma2004/citeqa-eval`, test split),
mean of 3 eval seeds, vLLM, temperature 0.7, top_p 0.8, top_k 20.

| Measure | Qwen3-4B-Instruct-2507 | This model | After GRPO (submitted) |
|---|---|---|---|
| Grounded accuracy | 0.6049 | 0.9198 | 0.9228 |
| Citation validity | 0.5965 | 0.9643 | 0.9719 |
| Hallucinated citation rate | 0.152 | 0.0233 | 0.0139 |
| Answerable accuracy | 0.5688 | 0.9239 | 0.9384 |
| Refusal recall | 0.8125 | 0.8958 | 0.8333 |
| Refusal precision | 1.0 | 1.0 | 1.0 |
| IFEval (%) | 82.44 | 82.44 | 82.0 |
| MMLU-Pro (%) | 55.0 | 56.33 | 57.0 |
| GSM8K (%) | 93.44 | 92.44 | 92.67 |
| BFCL (%) | 92.83 | 93.0 | 92.67 |

This model refuses unanswerable questions more often than the submitted one, and cites less reliably.
