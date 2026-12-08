---
license: other
language: [en]
task_categories: [text-generation]
tags: [citations, grounded-qa, grpo, halo, white-circle-halo-competition]
---

# citeqa-grpo-h1-verifier

Made for the White Circle Halo Competition: offline GRPO data for the comparison arm,
[citeqa-qwen3-4b-grpo-h1-verifier](https://huggingface.co/hksharma2004/citeqa-qwen3-4b-grpo-h1-verifier), trained
with [Halo](https://github.com/whitecircle/halo). It holds the same 242 prompts and the same sampled answers as
[citeqa-grpo-h1-wc](https://huggingface.co/datasets/hksharma2004/citeqa-grpo-h1-wc), which trained the submitted
model. Only `rewards` differs: here it is the citation verifier alone, so the two datasets isolate what the White
Circle term adds. That card describes how the prompts were built and how the verifier scores an answer.

The writeup, with real examples and a quote checker you can try: [hksharma2004/citeqa](https://huggingface.co/spaces/hksharma2004/citeqa).

## Format

- `id`: item id.
- `prompt`: system prompt and user message (document sections and question) in chat format.
- `completions`: the answers sampled from the SFT model, each a one-message assistant turn.
- `rewards`: one float per completion, the verifier reward in [0, 1].
- `reward_parts`: a JSON string, one `{"verifier": ..., "whitecircle": ...}` per completion. The White Circle
  score is recorded but not added to the reward.

Each row's license is that of its source document; see
[citeqa-docs](https://huggingface.co/datasets/hksharma2004/citeqa-docs) for the URL and license of every page.
