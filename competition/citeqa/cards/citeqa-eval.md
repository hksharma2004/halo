# citeqa-eval

Held-out items for cited document QA, made for the White Circle Halo Competition. No document behind these items
appears in [citeqa-sft]({sft_repo}).

| split | items | purpose |
|---|---|---|
| eval | {eval_rows} | model selection during development |
| test | {test_rows} | the reported numbers |

The 30-document fresh pool is listed in citeqa-docs and kept unused, so new items can be written from documents
no model saw: `python competition/citeqa/make_items.py --split fresh ...`.

Each item has `question`, `sections` (the context shown to the model), `answerable`, `gold_answer`,
`gold_sections`, `support_quotes` and provenance. About 20% are unanswerable: the gold section is left out and
every checker model agreed the rest do not answer.

Scoring (`competition/citeqa/evaluate.py`, deterministic, no judge model): an answer is grounded when every quote
is an exact substring of the section it names, the citations cover its claims and the quoted spans hold the gold
answer; an unanswerable item is grounded only by the exact refusal. Grounded accuracy is the headline.
