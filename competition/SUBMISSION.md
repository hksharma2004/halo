# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, nebius, openrouter, firecrawl, lovable, white-circle, baseten
- Team lead: @hksharma2004
- Branch of the public fork that holds the final code: work

## What changed and why

Small models handed a few document sections often answer correctly and then cite a sentence that isn't in the
section, or answer a question the sections never covered. I post-trained Qwen3-4B-Instruct-2507 with Halo to
stop doing both. Each claim now ends with a quote copied word for word from its section (`[S3: "exact span"]`),
and when no section has the answer the model says exactly `Not found in the provided documents.`

Because the quotes are verbatim, a plain string match can check every one of them. That same check filters the
training data, scores the reward and grades the eval. Training starts with LoRA SFT on questions written from
permissively licensed documentation. Then offline GRPO runs on 242 hard prompts that the SFT model still got
wrong, with a mean reward of 0.85 or less. The GRPO reward adds the citation check to half the score of five
White Circle policies, which catch what a string match can't see: a claim with no support, a citation that
doesn't back its claim, pasting whole passages, a wrong refusal, and padding. All the code is in
`competition/citeqa/`, and Halo itself is unchanged.

## Result

Grounded accuracy goes from **0.6049 for the base model to 0.9228 after SFT and GRPO**. The test set is the 108
questions in the test split of `hksharma2004/citeqa-eval`, from 41 documents that no training row comes from.
Each number is the mean of eval seeds 0, 1 and 2, with vLLM on one H100, temperature 0.7, top_p 0.8, top_k 20
and up to 512 new tokens. The training seed is 42.

| Measure | Base | Final |
|---|---|---|
| Grounded accuracy, SFT stage only | 0.6049 | 0.9198 |
| Citation validity | 0.5965 | 0.9719 |
| Hallucinated citation rate (lower is better) | 0.152 | 0.0139 |
| Answerable accuracy | 0.5688 | 0.9384 |
| Refusal recall | 0.8125 | 0.8333 |
| Refusal precision | 1.0 | 1.0 |
| IFEval (%) | 82.44 | 82.0 |
| MMLU-Pro (%) | 55.0 | 57.0 |
| GSM8K (%) | 93.44 | 92.67 |
| BFCL (%) | 92.83 | 92.67 |

The gain holds on questions written after training. DeepSeek-V4.1-Flash-1017 on Baseten wrote 75 fresh items
from 29 documents that no training row, eval item or test item came from, and they are the `fresh` split of
`hksharma2004/citeqa-eval`. On them, grounded accuracy goes from 0.6756 for the base model to 0.9067 after SFT and
0.9156 after GRPO, and hallucinated citations fall from 17.9% to 3.36%.

I trained both rewards on the same GRPO prompts. The citation check alone gives grounded accuracy 0.9198 and
2.08% hallucinated citations, and adding White Circle gives 0.9228 and 1.39%. The `metrics.json` of every model I
evaluated is in `competition/citeqa/results/`.

## How to reproduce

```bash
bash competition/citeqa/train.sh /tmp/citeqa-train
```

This needs one H100 and retrains the model from the public datasets. It runs LoRA SFT (414 s of training),
merges the adapter, runs offline GRPO (750 s) and merges again. A rerun from a clean copy in the public Halo
image took 20 min 34 s end to end. To score a model, run this in the vLLM image, and
swap `--model` for `Qwen/Qwen3-4B-Instruct-2507` to score the base model:

```bash
python competition/citeqa/evaluate.py --model hksharma2004/citeqa-qwen3-4b-grpo-h1-wc --backend vllm \
    --data hksharma2004/citeqa-eval@test --seeds 0 1 2 --out /tmp/citeqa-eval
```

The generator that wrote the eval can write fresh items from any new document. It needs a `NEBIUS_API_KEY` or
an `OPENROUTER_API_KEY`, and `evaluate.py --data fresh.jsonl` scores what it writes:

```bash
python competition/citeqa/make_items.py --file new_doc.md --per-doc 10 --providers nebius:1 --out fresh.jsonl
```

## What it builds on

citeqa builds on [DocuSense](https://github.com/hksharma2004/docu-sense) (MIT), the team lead's own earlier
project. It is an MCP server that hands an agent the few sections that answer a question, each cited to the
exact passage, and citeqa trains a model to read that kind of input. No code is copied.

## Limits

The model works in English only, and only on the kinds of pages it trained on: software documentation
(Kubernetes, PostgreSQL, Django, Python) and US government health, workplace safety and consumer pages (CDC,
OSHA, FTC). Refusal recall is 0.8333, down from 0.8958 after SFT, because GRPO on hard answerable prompts made
the model a little more willing to answer. It reads at most seven sections and does no retrieval of its own, so
a large corpus needs a retriever in front of it. Models wrote the questions and the filters are mechanical. The
citation check confirms that a quote exists and holds the gold answer, but not that the sentence around it says
the same thing; only the White Circle policies trained that.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hksharma2004, 2026-12-03
