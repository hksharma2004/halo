# citeqa-eval

Held-out items for cited document QA, made for the White Circle Halo Competition. No document behind these items
appears in [citeqa-sft]({sft_repo}).

| split | items | purpose |
|---|---|---|
| eval | {eval_rows} | model selection during development |
| test | {test_rows} | the reported numbers |
| fresh | {fresh_rows} | written after training, from the 30 reserved documents, to check that the gain holds |

The fresh split comes from the 30-document pool listed in citeqa-docs, which no training row, eval item or test
item was drawn from. Its items were written after the models were trained, by the same generator with
DeepSeek-V4.1-Flash-1017 on Baseten Model APIs, and none shares a document with the training data. Anyone can
write more the same way: `python competition/citeqa/make_items.py --split fresh ...`.

Each item has `question`, `sections` (the context shown to the model), `answerable`, `gold_answer`,
`gold_sections`, `support_quotes` and provenance. About 20% are unanswerable: the gold section is left out and
every checker model agreed the rest do not answer.

Scoring (`competition/citeqa/evaluate.py`, deterministic, no judge model): an answer is grounded when every quote
is an exact substring of the section it names, the citations cover its claims and the quoted spans hold the gold
answer; an unanswerable item is grounded only by the exact refusal. Grounded accuracy is the headline.

The writeup, with real examples and a quote checker you can try: [hksharma2004/citeqa](https://huggingface.co/spaces/hksharma2004/citeqa).
