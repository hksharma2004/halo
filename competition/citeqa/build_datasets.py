# /// script
# requires-python = ">=3.10"
# dependencies = ["datasets>=3", "huggingface_hub>=0.30"]
# ///
"""Assemble the published datasets from generated items, replay rows and documents, and check contamination.

    uv run competition/citeqa/build_datasets.py --items-dir data/citeqa --replay data/citeqa/replay.jsonl \
        --docs data/citeqa/docs.jsonl --splits data/citeqa/splits.json --out data/citeqa/release \
        [--push <hf-user>]

Writes three datasets:
    citeqa-sft    train rows for Halo SFT: `prompt` (messages incl. the answer), `tools`, `question` (the text
                  `halo run deduplicate-dataset` compares) and provenance columns
    citeqa-eval   eval / test / fresh items: question, sections, answerable, gold_answer, provenance
    citeqa-docs   every document used, with its split, URL, license and hash
A training row whose question shares a 13-word sequence with any eval/test/fresh question or gold answer, or
that comes from a held-out document, is dropped and counted.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import build_messages  # noqa: E402

NGRAM = 13


def ngrams(text: str, n: int = NGRAM) -> set[tuple]:
    w = re.findall(r"[a-z0-9]+", text.lower())
    if len(w) < n:
        return {tuple(w)} if w else set()
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items-dir", default="data/citeqa", help="holds {train,eval,test,fresh}_items.jsonl")
    ap.add_argument("--replay", default="data/citeqa/replay.jsonl")
    ap.add_argument("--docs", default="data/citeqa/docs.jsonl")
    ap.add_argument("--splits", default="data/citeqa/splits.json")
    ap.add_argument("--replay-share", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default="data/citeqa/release")
    ap.add_argument("--push", help="HF user or org: push private datasets <push>/citeqa-{sft,eval,docs}")
    args = ap.parse_args()

    items_dir, out = Path(args.items_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = json.loads(Path(args.splits).read_text())
    held_docs = set(splits["eval"]) | set(splits["test"]) | set(splits["fresh"])
    held = {s: read_jsonl(items_dir / f"{s}_items.jsonl") for s in ("eval", "test", "fresh")}
    held_grams = set()
    for rows in held.values():
        for it in rows:
            held_grams |= ngrams(it["question"]) | ngrams(it["gold_answer"])

    stats = Counter()
    sft = []
    for it in read_jsonl(items_dir / "train_items.jsonl"):
        if it["doc_id"] in held_docs:
            stats["dropped_held_doc"] += 1
            continue
        if ngrams(it["question"]) & held_grams:
            stats["dropped_ngram_overlap"] += 1
            continue
        sft.append(
            {
                "kind": "docqa-answerable" if it["answerable"] else "docqa-unanswerable",
                "question": it["question"],
                "prompt": build_messages(it["sections"], it["question"])
                + [{"role": "assistant", "content": it["response"]}],
                "tools": "[]",
                "source": it["url"],
                "source_ref": it["id"],
                "license": it["license"],
                "generator": it["generator"],
                "verifier": json.dumps(it["verifier"]),
            }
        )
    replay = read_jsonl(Path(args.replay))
    rng = random.Random(args.seed)
    rng.shuffle(replay)
    n_replay = round(len(sft) * args.replay_share / (1 - args.replay_share))
    if len(replay) < n_replay:
        print(
            f"warning: {len(replay)} replay rows, {n_replay} wanted for a {args.replay_share:.0%} share",
            file=sys.stderr,
        )
    for r in replay[:n_replay]:
        sft.append({**r, "question": r["prompt"][0]["content"], "verifier": "{}"})
    rng.shuffle(sft)

    eval_rows = {
        s: [
            {
                **it,
                "sections": json.dumps(it["sections"]),
                "verifier": json.dumps(it["verifier"]),
                "gold_sections": it["gold_sections"],
                "support_quotes": it["support_quotes"],
            }
            for it in rows
        ]
        for s, rows in held.items()
        if rows
    }
    split_of = {d: s for s, ids in splits.items() for d in ids}
    docs = [
        {
            "doc_id": d["doc_id"],
            "split": split_of.get(d["doc_id"], "unused"),
            "source": d["source"],
            "url": d["url"],
            "license": d["license"],
            "license_url": d["license_url"],
            "title": d["title"],
            "scraped_at": d["scraped_at"],
            "sha256": d["sha256"],
            "n_sections": len(d["sections"]),
        }
        for d in read_jsonl(Path(args.docs))
    ]

    for name, rows in [("citeqa-sft", sft), ("citeqa-docs", docs)]:
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    for s, rows in eval_rows.items():
        (out / f"citeqa-eval-{s}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    mix = Counter(r["kind"] for r in sft)
    report = {
        "sft_rows": len(sft),
        "mix": dict(mix),
        "mix_share": {k: v / len(sft) for k, v in mix.items()},
        "eval_rows": {s: len(r) for s, r in eval_rows.items()},
        "docs": len(docs),
        **stats,
    }
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))

    if args.push:
        from datasets import Dataset, DatasetDict  # noqa: PLC0415 - only needed to publish

        DatasetDict({"train": Dataset.from_list(sft)}).push_to_hub(f"{args.push}/citeqa-sft", private=True)
        DatasetDict({s: Dataset.from_list(r) for s, r in eval_rows.items()}).push_to_hub(
            f"{args.push}/citeqa-eval", private=True
        )
        DatasetDict({"train": Dataset.from_list(docs)}).push_to_hub(f"{args.push}/citeqa-docs", private=True)


if __name__ == "__main__":
    main()
