# citeqa-sft

Training data for answering questions from provided document sections with a verbatim quote after every claim,
or replying exactly `Not found in the provided documents.` when no section holds the answer.
Made for the White Circle Halo Competition and used to fine-tune Qwen/Qwen3-4B-Instruct-2507 with
[Halo](https://github.com/whitecircle/halo).

{sft_rows} rows: {doc_qa_rows} document-QA rows and {replay_rows} replay rows ({replay_pct}%) that keep the base
model's general skills (chat, instruction following, math, tool calls).

The writeup, with real examples and a quote checker you can try: [hksharma2004/citeqa](https://huggingface.co/spaces/hksharma2004/citeqa).

## Format

`prompt` is the full conversation in chat format, assistant answer included; `tools` is a JSON string (empty
except on tool-call replay rows); `question` is the question text; the other columns give provenance: source
document, URL, license and the model that wrote the row.

An answer looks like:

```
The default is 30 seconds [S2: "terminationGracePeriodSeconds defaults to 30 seconds"].
```

## How it was built

1. **Documents.** {n_docs} pages from seven permissively licensed or public-domain sources (Kubernetes, PostgreSQL,
   Django, Python, FTC consumer advice, OSHA, CDC), scraped with Firecrawl and split into sections.
2. **Split by document.** Train, eval, test and a fresh pool are disjoint sets of documents.
3. **Items.** A writer model reads one section and writes a question with quotes copied from it; the context shown
   with the question is that section plus BM25 distractor sections from the same document. A second call answers
   in the citation format. About 20% of items drop the gold section, and every checker model must agree the
   remaining sections do not answer the question.
4. **Filters.** An answer is kept only if every quote is an exact substring of the section it names, the
   citations cover every claim, it cites the gold section, and the quoted spans hold the gold answer.
5. **Contamination.** A training row is dropped if it comes from a held-out document or shares a 13-word sequence
   with any eval, test or fresh question or gold answer ({dropped_overlap} dropped).
6. **Replay.** Answers sampled from the base model itself on UltraChat (MIT), Tulu 3 IF personas (ODC-BY), GSM8K
   train (MIT) and Hermes function calling v1 (Apache-2.0).

Writers: {writers}.

## Licenses

Each row carries the license of the document it came from: CC-BY-4.0 (Kubernetes), PostgreSQL License,
BSD-3-Clause (Django), PSF-2.0 (Python), US government public domain (FTC, OSHA, CDC). Replay rows follow their
source datasets.

## Limitations

English only; technical documentation and US public-health and consumer pages. Questions are written by models
and filtered mechanically, so a small share may be awkward or trivially phrased.
