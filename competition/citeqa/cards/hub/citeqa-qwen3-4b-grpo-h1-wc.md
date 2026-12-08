---
base_model: Qwen/Qwen3-4B-Instruct-2507
license: apache-2.0
language: [en]
library_name: transformers
pipeline_tag: text-generation
tags: [citations, grounded-qa, rag, grpo, halo, white-circle-halo-competition]
datasets: [hksharma2004/citeqa-sft, hksharma2004/citeqa-grpo-h1-wc, hksharma2004/citeqa-eval]
---

# citeqa-qwen3-4b

Made for the White Circle Halo Competition: Qwen3-4B-Instruct-2507, post-trained with
[Halo](https://github.com/whitecircle/halo) to answer only from the document sections it is given. Every claim ends with a verbatim quote from
the section it came from, and when no section holds the answer it replies exactly
`Not found in the provided documents.`

```
The default is 30 seconds [S2: "terminationGracePeriodSeconds defaults to 30 seconds"].
```

A quote in this format can be checked with a string match, so an application can verify every citation before
showing it.

The writeup, with real examples and a quote checker you can try: [hksharma2004/citeqa](https://huggingface.co/spaces/hksharma2004/citeqa).

## Results

108 held-out questions from 41 documents no training row came from (`hksharma2004/citeqa-eval`, test split),
mean of 3 eval seeds, vLLM, temperature 0.7, top_p 0.8, top_k 20.

| Measure | Qwen3-4B-Instruct-2507 | This model |
|---|---|---|
| Grounded accuracy (correct answer with every quote verbatim, or correct refusal) | 0.6049 | **0.9228** |
| Citation validity (share of quotes found verbatim) | 0.5965 | 0.9719 |
| Hallucinated citation rate | 0.152 | 0.0139 |
| Answerable accuracy | 0.5688 | 0.9384 |
| Refusal recall | 0.8125 | 0.8333 |
| Refusal precision | 1.0 | 1.0 |
| IFEval (%) | 82.44 | 82.0 |
| MMLU-Pro (%) | 55.0 | 57.0 |
| GSM8K (%) | 93.44 | 92.67 |
| BFCL (%) | 92.83 | 92.67 |

## Prompt format

Use this system prompt and number the sections `S1`, `S2`, and so on. The model was trained with up to seven
sections and about 14,000 characters of context.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

REFUSAL = "Not found in the provided documents."
SYSTEM = (
    "You answer questions using only the provided document sections.\n"
    "Rules:\n"
    '1. Support every claim with a citation of the form [S<n>: "<exact span>"], where the span is copied '
    "word for word from section S<n>.\n"
    "2. Quote only text that appears in that section. Never cite a section that was not provided.\n"
    "3. Be concise: answer the question directly, without preamble.\n"
    f'4. If the sections do not contain the answer, reply exactly: "{REFUSAL}"'
)

sections = [
    {"id": "S1", "title": "Pod lifecycle", "text": "..."},
    {"id": "S2", "title": "Termination of Pods", "text": "..."},
]
question = "How long does Kubernetes wait before killing a terminating pod by default?"
context = "\n\n".join(f"[{s['id']}] {s['title']}\n{s['text']}" for s in sections)
messages = [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": f"Document sections:\n\n{context}\n\nQuestion: {question}"},
]

repo = "hksharma2004/citeqa-qwen3-4b-grpo-h1-wc"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype="auto", device_map="auto")
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
output = model.generate(inputs, max_new_tokens=512, temperature=0.7, top_p=0.8, top_k=20, do_sample=True)
print(tokenizer.decode(output[0][inputs.shape[1]:], skip_special_tokens=True))
```

`competition/citeqa/common.py` in the training repository has `check_response`, which verifies each quote
against its section.

## Training

1. **LoRA SFT** (r 64, 2 epochs, lr 1e-4) on [citeqa-sft](https://huggingface.co/datasets/hksharma2004/citeqa-sft):
   questions written by DeepSeek-V4.1-Flash and Qwen3-235B-A22B-2507 from permissively licensed documentation,
   every reference answer checked by a citation verifier, plus 15% answers sampled from the base model to keep
   its general skills.
2. **Offline GRPO** (LoRA r 32, 1 epoch, lr 1e-5) on
   [citeqa-grpo-h1-wc](https://huggingface.co/datasets/hksharma2004/citeqa-grpo-h1-wc): 242 hard prompts, each with up to
   8 answers sampled from the SFT model, kept only where the SFT model scored a mean reward of 0.85 or less. The
   reward is the citation verifier plus 0.5 x the score of five White Circle policies: unsupported claim,
   citation that does not support its claim, whole-passage quoting, wrong refusal and padding.

Both stages ran on one H100 on Modal. `bash competition/citeqa/train.sh` in the training repository retrains
the model from the public datasets.

## Limitations

- English only, on software documentation (Kubernetes, PostgreSQL, Django, Python) and US government health, workplace safety and consumer pages (CDC, OSHA, FTC).
- Refusal recall is 0.8333, against 0.8958 after SFT alone: GRPO on hard answerable prompts made the model
  slightly more willing to answer.
- It reads the sections it is given and does no retrieval of its own.
- The verifier checks that a quote exists and holds the answer; whether the sentence around it says what the
  quote says was trained only through the White Circle policies.
