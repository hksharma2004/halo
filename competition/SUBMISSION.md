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
documentation, then offline GRPO on samples from the SFT model. The GRPO reward adds White Circle policies that
penalize whole-passage quoting, unsupported claims, wrong refusals and padding. All code is in
`competition/citeqa/`; Halo itself is unchanged.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

[DocuSense](https://github.com/hksharma2004/docu-sense) (MIT), the team lead's own earlier project: an MCP
server that gives an agent the few sections that answer a question, each cited to the exact passage. citeqa
trains a model to read exactly that kind of input. No code is copied.

## Limits

English only, and only on the kinds of documents it was trained on: technical documentation and US public
health and consumer pages. The context is at most five sections, so retrieval over a large corpus is out of
scope. The questions are written by models and filtered mechanically. The verifier checks that a quote exists
and holds the gold answer; whether the claim around it says what the quote says is left to the White Circle
policies.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hksharma2004, 2026-12-03
