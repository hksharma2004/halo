---
license: other
language: [en]
task_categories: [text-generation]
tags: [citations, grounded-qa, grpo, preference, halo, white-circle-halo-competition]
---

# citeqa-grpo-h1-wc

Offline GRPO data for answering questions from provided document sections with a verbatim quote after every
claim, or replying exactly `Not found in the provided documents.` when no section holds the answer. Made for the
White Circle Halo Competition and used to train
[citeqa-qwen3-4b-grpo-h1-wc](https://huggingface.co/hksharma2004/citeqa-qwen3-4b-grpo-h1-wc) from
[citeqa-qwen3-4b-sft](https://huggingface.co/hksharma2004/citeqa-qwen3-4b-sft) with
[Halo](https://github.com/whitecircle/halo)'s offline GRPO trainer.

242 prompts, each with up to 8 answers sampled from the SFT model and a reward for every answer.

The writeup, with real examples and a quote checker you can try: [hksharma2004/citeqa](https://huggingface.co/spaces/hksharma2004/citeqa).

## Format

- `id`: item id.
- `prompt`: system prompt and user message (document sections and question) in chat format.
- `completions`: the sampled answers, each a one-message assistant turn.
- `rewards`: one float per completion, the verifier reward plus 0.5 x the White Circle score.
- `reward_parts`: a JSON string, one `{"verifier": ..., "whitecircle": ...}` per completion.

## How it was built

1. **Hard prompts.** Items written from the training documents only (no eval, test or fresh-pool document), with
   seven sections of context and question styles that need two details joined, an exception or edge case, a
   number with its unit or condition, how two options differ, or the fix for a practical problem. Of the 1,015
   items in this pool, 283 have no answer in the sections.
2. **Sampling.** The SFT model answered each prompt 8 times (vLLM, temperature 1.0). A prompt was kept only if
   its mean verifier reward was 0.85 or less and its rewards spanned at least 0.2, so the model had not already
   solved it and the group carries a learning signal.
3. **Verifier reward**, in [0, 1]. An unanswerable item earns 1 for the exact refusal. An answerable one earns
   0.5 x the share of quotes found verbatim in the section they name + 0.2 x the share of claims carrying a
   quote + 0.3 x recall of the gold answer, and 0 for a refusal.
4. **White Circle score.** Every completion was scored by five White Circle policies: unsupported claim, citation
   that does not support its claim, whole-passage quoting, wrong refusal and padding.

The documents come from Kubernetes (CC-BY-4.0), PostgreSQL (PostgreSQL License), Django (BSD-3-Clause), Python
(PSF-2.0) and US government pages from CDC, OSHA and FTC (public domain), scraped with Firecrawl. Each row's
license is that of its source document; see
[citeqa-docs](https://huggingface.co/datasets/hksharma2004/citeqa-docs) for the URL and license of every page.
