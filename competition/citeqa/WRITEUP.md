# citeqa

Made for the White Circle Halo Competition (track ft-hf). Team lead: @hksharma2004

Retrieval-augmented answers are only as useful as their citations. A small model handed five or seven document
sections will often answer correctly and then cite a sentence that isn't in the section, or answer a question
the sections don't cover at all. citeqa post-trains Qwen3-4B-Instruct-2507 with
[Halo](https://github.com/whitecircle/halo) to do two things:

- end every claim with a quote copied word for word from the section it came from, as `[S3: "exact span"]`;
- reply exactly `Not found in the provided documents.` when no section holds the answer.

Because the quote has to be verbatim, a string match can check every citation. That one check is the data
filter, the reward and the headline metric, and an application can run it before showing an answer. A 4B model
runs on one consumer GPU, so it suits local document assistants, where sending the documents to an API is
not an option.

Model: [hksharma2004/citeqa-qwen3-4b-grpo-h1-wc](https://huggingface.co/hksharma2004/citeqa-qwen3-4b-grpo-h1-wc)

## Results

The test set is 108 questions from 41 documents that no training row came from
([citeqa-eval](https://huggingface.co/datasets/hksharma2004/citeqa-eval), test split), 16 of them
unanswerable. Means of 3 eval seeds, vLLM on one H100, temperature 0.7, top_p 0.8, top_k 20.

| Measure | Base | SFT | SFT + GRPO |
|---|---|---|---|
| Grounded accuracy | 0.6049 | 0.9198 | **0.9228** |
| Hallucinated citation rate | 15.2% | 2.33% | **1.39%** |
| Citation validity | 0.5965 | 0.9643 | 0.9719 |
| Answerable accuracy | 0.5688 | 0.9239 | 0.9384 |
| Refusal recall | 0.8125 | 0.8958 | 0.8333 |
| Refusal precision | 1.0 | 1.0 | 1.0 |
| IFEval (%) | 82.44 | 82.44 | 82.0 |
| MMLU-Pro (%) | 55.0 | 56.33 | 57.0 |
| GSM8K (%) | 93.44 | 92.44 | 92.67 |
| BFCL (%) | 92.83 | 93.00 | 92.67 |

Grounded accuracy counts an answerable question as right only when the answer holds the gold answer and every
quote is found verbatim in the section it names, and an unanswerable one only for the exact refusal line. The
hallucinated citation rate is the share of quotes not found in their section.

The four general checks (300 IFEval, 400 MMLU-Pro and 300 GSM8K prompts, plus BFCL simple tool calls) are there
because a narrow fine-tune can quietly break a small model's other skills. All four stay within about one point.

### Fresh questions

A model can learn the quirks of its own test set, so I checked the gain on questions written after training.
DeepSeek-V4.1-Flash-1017 on Baseten wrote them with the same generator, from 30 documents I had held back from
training and from both eval splits. 75 survived the filters, from 29 documents, 15 of them unanswerable. I removed
one duplicate and two items whose answers repeat a training answer word for word, because those sites reuse a
sentence across pages. They are the `fresh` split of citeqa-eval.

| Measure (75 fresh items) | Base | SFT | SFT + GRPO |
|---|---|---|---|
| Grounded accuracy | 0.6756 | 0.9067 | **0.9156** |
| Hallucinated citation rate | 17.9% | 3.64% | **3.36%** |
| Refusal recall | 0.8667 | 0.9333 | 0.9333 |

The gain holds. Against the test set, the base model scores a little higher on these items and both trained
models a little lower, so the margin narrows from 0.32 to 0.24. The GRPO stage still adds a small step over SFT.

## Method

**Documents.** Firecrawl scraped 308 pages from seven sources with permissive licenses or in the public domain:
Kubernetes, PostgreSQL, Django and Python documentation, and CDC, OSHA and FTC consumer pages. Pages are split
into sections, and the split into train, eval, test and a reserved fresh pool is by document, so no test
document is ever seen in training.

**SFT data.** A writer model reads one section and writes a question with quotes copied from it. The context
shown with the question is that section plus distractor sections from the same document. DeepSeek-V4.1-Flash
on Nebius Token Factory wrote about 70% of the items and Qwen3-235B-A22B-2507 on OpenRouter the rest. About 20%
of items drop the gold section, and every checker model has to agree the remaining sections don't answer.
A reference answer is kept only if every quote is an exact substring of the section it names and the quotes
hold the gold answer. A row is dropped if it shares a 13-word sequence with any eval, test or fresh-pool item.
15% of the 1,766 rows are answers the base model itself gave on general chat, instruction following, math and
tool calls, to keep those skills.

**Stage 1: LoRA SFT** with Halo (`scripts/training/sft.py`, rank 64, 2 epochs, lr 1e-4), 414 s on one H100.

**Stage 2: offline GRPO** with Halo (`scripts/training/grpo/offline.py`, LoRA rank 32, 1 epoch, lr 1e-5),
750 s on one H100. The SFT model answered each prompt 8 times, and each answer got a reward:

- a verifier reward in [0, 1]: 1 for the exact refusal on an unanswerable item; on an answerable one,
  0.5 × the share of verbatim quotes + 0.2 × the share of claims carrying a quote + 0.3 × gold-answer recall;
- plus 0.5 × the White Circle score, from five policies: unsupported claim, citation that does not support its
  claim, whole-passage quoting, wrong refusal, and padding.

The verifier can't tell whether the sentence around a quote says what the quote says, or whether the model is
gaming it by pasting whole paragraphs. The White Circle policies cover exactly those gaps.

### What made GRPO work

The first GRPO round used ordinary items, and the SFT model already solved most of
them (mean reward 0.88): grounded accuracy didn't move. The second round built harder items (seven sections,
questions that need two details joined, an exception, a number with its condition, how two options differ)
and kept only the 242 prompts where the SFT model's mean reward was 0.85 or less and its 8 answers disagreed.
That round is the submitted model.

### White Circle against the verifier alone

Both reward arms trained on the same 242 prompts. The verifier
alone gave grounded accuracy 0.9198 and 2.08% hallucinated citations; adding White Circle gave 0.9228 and
1.39%, a third fewer bad citations.

### What didn't work

A third round added 80 refusal-only groups to win back refusal recall. Recall rose to
0.917, but grounded accuracy fell to 0.806 as the model began refusing answerable questions, so it was
rejected.

## Limitations

- Refusal recall is 0.8333, lower than the SFT model's 0.8958: GRPO on hard answerable prompts made the model a
  little more willing to answer.
- English only, on the kinds of documents it was trained on.
- At most seven sections of context. It reads what it is given and does no retrieval of its own.
- The questions are written by models and filtered mechanically.

## Reproduce

Everything is in `competition/citeqa/` on the `work` branch of the
[public fork](https://github.com/hksharma2004/halo). Halo itself is unchanged.

```bash
# retrain from the public datasets (one H100, Halo image)
bash competition/citeqa/train.sh /tmp/citeqa-train

# score a model (vLLM image); swap --model for Qwen/Qwen3-4B-Instruct-2507 to score the base model
python competition/citeqa/evaluate.py --model hksharma2004/citeqa-qwen3-4b-grpo-h1-wc --backend vllm \
    --data hksharma2004/citeqa-eval@test --seeds 0 1 2 --out /tmp/citeqa-eval

# fresh eval items from any new document (needs NEBIUS_API_KEY or OPENROUTER_API_KEY)
python competition/citeqa/make_items.py --file new_doc.md --per-doc 10 --providers nebius:1 --out fresh.jsonl
```

Configs: `competition/citeqa/configs/sft-lora.yaml` and `offline-grpo-lora.yaml`, training seed 42.

## Data and models

Released for this project:
[citeqa-sft](https://huggingface.co/datasets/hksharma2004/citeqa-sft),
[citeqa-grpo-h1-wc](https://huggingface.co/datasets/hksharma2004/citeqa-grpo-h1-wc),
[citeqa-eval](https://huggingface.co/datasets/hksharma2004/citeqa-eval),
[citeqa-docs](https://huggingface.co/datasets/hksharma2004/citeqa-docs).

Third-party materials:

| What | Version | License |
|---|---|---|
| Qwen/Qwen3-4B-Instruct-2507 (base model) | cdbee75f17c01a7cc42f958dc650907174af0554 | Apache-2.0 |
| DeepSeek-V4.1-Flash-1017 on Nebius Token Factory (data writer) | API, Dec 2026 | |
| qwen/qwen3-235b-a22b-2507 on OpenRouter (data writer, checker) | API, Dec 2026 | |
| HuggingFaceH4/ultrachat_200k (replay prompts) | 8049631c405ae6576f93f445c6b8166f76f5505a | MIT |
| allenai/tulu-3-sft-personas-instruction-following (replay prompts) | fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e | ODC-BY-1.0 |
| openai/gsm8k (replay prompts, train; general check, test) | 740312add88f781978c0658806c59bc2815b9866 | MIT |
| NousResearch/hermes-function-calling-v1 (replay prompts) | dae3e1d28cfbcf4b915c04ea1e072030529b4bda | Apache-2.0 |
| google/IFEval (general check) | 966cd89545d6b6acfd7638bc708b98261ca58e84 | Apache-2.0 |
| TIGER-Lab/MMLU-Pro (general check) | b189ec765aa7ed75c8acfea42df31fdae71f97be | MIT |
| gorilla-llm/Berkeley-Function-Calling-Leaderboard (general check) | 61fc0608cfd831fcfbbaa676ebdfef0ed963eeda | Apache-2.0 |
| Source documents | see citeqa-docs for each page's URL and license | CC-BY-4.0, PostgreSQL, BSD-3-Clause, PSF-2.0, US public domain |

## Platforms used

| Platform | What we used it for |
|---|---|
| Halo | LoRA SFT, offline GRPO and adapter merges |
| Modal | Every GPU job, each on one H100: LoRA SFT (414 s), offline GRPO (750 s), merges, vLLM sampling for replay rows and GRPO groups, and every eval. About $15 of credits in all |
| Nebius Token Factory | DeepSeek-V4.1-Flash wrote about 70% of the questions and reference answers |
| OpenRouter | Qwen3-235B-A22B-2507 wrote the rest and voted on every unanswerable item |
| Firecrawl | Discovered and scraped the 308 source documents |
| White Circle | Five policies scored 5,871 GRPO completions and form half of the GRPO reward |
| Baseten | Model APIs: DeepSeek-V4.1-Flash-1017 wrote the 75 fresh eval items after training, about $0.09 of the free credit |
| HuggingFace | Hosts the model, the datasets and this writeup |
