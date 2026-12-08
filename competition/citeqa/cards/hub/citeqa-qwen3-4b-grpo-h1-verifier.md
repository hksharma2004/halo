---
base_model: hksharma2004/citeqa-qwen3-4b-sft
license: apache-2.0
language: [en]
library_name: transformers
pipeline_tag: text-generation
tags: [citations, grounded-qa, rag, grpo, halo, white-circle-halo-competition]
datasets: [hksharma2004/citeqa-grpo-h1-verifier, hksharma2004/citeqa-eval]
---

# citeqa-qwen3-4b-grpo-h1-verifier

Made for the White Circle Halo Competition as the comparison arm for
[citeqa-qwen3-4b-grpo-h1-wc](https://huggingface.co/hksharma2004/citeqa-qwen3-4b-grpo-h1-wc), the submitted model.
Both start from [citeqa-qwen3-4b-sft](https://huggingface.co/hksharma2004/citeqa-qwen3-4b-sft) and train with
[Halo](https://github.com/whitecircle/halo)'s offline GRPO on the same 242 prompts, with the same answers and
settings (LoRA rank 32, 1 epoch, learning rate 1e-5, one H100 on Modal). The only difference is the reward. This
model's reward is the citation verifier alone, from
[citeqa-grpo-h1-verifier](https://huggingface.co/datasets/hksharma2004/citeqa-grpo-h1-verifier); the submitted
model adds 0.5 x the score of five White Circle policies.

The writeup, with real examples and a quote checker you can try: [hksharma2004/citeqa](https://huggingface.co/spaces/hksharma2004/citeqa).

## Results

108 held-out questions from 41 documents no training row came from (`hksharma2004/citeqa-eval`, test split),
mean of 3 eval seeds, vLLM, temperature 0.7, top_p 0.8, top_k 20.

| Measure | SFT | This model (verifier reward) | Submitted (verifier + White Circle) |
|---|---|---|---|
| Grounded accuracy | 0.9198 | 0.9198 | 0.9228 |
| Citation validity | 0.9643 | 0.9648 | 0.9719 |
| Hallucinated citation rate | 0.0233 | 0.0208 | 0.0139 |
| Answerable accuracy | 0.9239 | 0.9348 | 0.9384 |
| Refusal recall | 0.8958 | 0.8333 | 0.8333 |
| IFEval (%) | 82.44 | 81.22 | 82.0 |
| MMLU-Pro (%) | 56.33 | 56.83 | 57.0 |
| GSM8K (%) | 92.44 | 92.11 | 92.67 |
| BFCL (%) | 93.0 | 92.67 | 92.67 |

With the White Circle term, hallucinated citations fall by a third against this model, from 2.08% to 1.39%.
The prompt format is on the submitted model's card.
