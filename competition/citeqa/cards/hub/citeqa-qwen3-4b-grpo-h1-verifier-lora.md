---
base_model: hksharma2004/citeqa-qwen3-4b-sft
license: apache-2.0
language: [en]
library_name: peft
pipeline_tag: text-generation
tags: [citations, grounded-qa, rag, grpo, lora, halo, white-circle-halo-competition]
datasets: [hksharma2004/citeqa-grpo-h1-verifier]
---

# citeqa-qwen3-4b-grpo-h1-verifier-lora

Made for the White Circle Halo Competition: the LoRA adapter of the comparison arm. Offline GRPO with
[Halo](https://github.com/whitecircle/halo) trained it on top of
[citeqa-qwen3-4b-sft](https://huggingface.co/hksharma2004/citeqa-qwen3-4b-sft), rewarded by the citation verifier
alone. Merged into that model, it gives
[citeqa-qwen3-4b-grpo-h1-verifier](https://huggingface.co/hksharma2004/citeqa-qwen3-4b-grpo-h1-verifier), whose
card compares it with the submitted model.

Rank 32, alpha 64, on every attention and MLP projection, 1 epoch at learning rate 1e-5 on
[citeqa-grpo-h1-verifier](https://huggingface.co/datasets/hksharma2004/citeqa-grpo-h1-verifier).

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("hksharma2004/citeqa-qwen3-4b-sft", torch_dtype="auto")
model = PeftModel.from_pretrained(base, "hksharma2004/citeqa-qwen3-4b-grpo-h1-verifier-lora")
```

The writeup, with real examples and a quote checker you can try: [hksharma2004/citeqa](https://huggingface.co/spaces/hksharma2004/citeqa).
