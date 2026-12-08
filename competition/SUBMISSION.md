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

Qwen3-4B-Instruct-2507 is post-trained with Halo to answer only from the document sections it is given. Every
claim ends with a verbatim quote (`[S3: "exact span"]`), and when no section holds the answer the model replies
exactly `Not found in the provided documents.` A string match checks every quote, so the data filter and the
reward are both a plain verifier. Training is LoRA SFT on questions written from permissively licensed
documentation, then offline GRPO on 242 hard prompts: items with more distractor sections and harder question
styles, kept only where the SFT model scored a mean reward of 0.85 or less. The GRPO reward is the verifier plus
0.5 x the score of five White Circle policies: unsupported claim, citation that does not support its claim,
whole-passage quoting, wrong refusal and padding. All code is in `competition/citeqa/`; Halo itself is
unchanged.

## Result

Grounded accuracy on the 108 test items of `hksharma2004/citeqa-eval` (41 documents no training row comes
from): **0.6049 for the base model, 0.9228 after SFT and GRPO**. Means over eval seeds 0, 1 and 2; vLLM on one
H100, temperature 0.7, top_p 0.8, top_k 20, at most 512 new tokens; training seed 42.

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

On the same GRPO prompts, the verifier reward alone gives grounded accuracy 0.9198 and a hallucinated citation
rate of 2.08%; adding the White Circle term gives 0.9228 and 1.39%. Every model's `metrics.json` is in
`competition/citeqa/results/`.

## How to reproduce

```bash
bash competition/citeqa/train.sh /tmp/citeqa-train
```

One H100. It retrains from the public datasets: LoRA SFT (414 s of training), a merge, offline GRPO (750 s),
and a second merge. To score a model, in the vLLM image (swap `--model` for `Qwen/Qwen3-4B-Instruct-2507` to
score the base model):

```bash
python competition/citeqa/evaluate.py --model hksharma2004/citeqa-qwen3-4b-grpo-h1-wc --backend vllm \
    --data hksharma2004/citeqa-eval@test --seeds 0 1 2 --out /tmp/citeqa-eval
```

Fresh items for the same eval come from the generator that wrote it, on any document. It needs a
`NEBIUS_API_KEY` or `OPENROUTER_API_KEY`, and `evaluate.py --data fresh.jsonl` scores the result:

```bash
python competition/citeqa/make_items.py --file new_doc.md --per-doc 10 --providers nebius:1 --out fresh.jsonl
```

## What it builds on

[DocuSense](https://github.com/hksharma2004/docu-sense) (MIT), the team lead's own earlier project: an MCP
server that gives an agent the few sections that answer a question, each cited to the exact passage. citeqa
trains a model to read exactly that kind of input. No code is copied.

## Limits

English only, and only on the kinds of documents it was trained on: software documentation (Kubernetes,
PostgreSQL, Django, Python) and US government health, workplace safety and consumer pages (CDC, OSHA, FTC). Refusal recall is 0.8333 against 0.8958 after SFT alone: GRPO on hard answerable prompts made
the model slightly more willing to answer. The context is at most seven sections, so retrieval over a large corpus is out of
scope. The questions are written by models and filtered mechanically. The verifier checks that a quote exists
and holds the gold answer; whether the claim around it says what the quote says is left to the White Circle
policies.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hksharma2004, 2026-12-03
