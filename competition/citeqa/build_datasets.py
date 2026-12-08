# /// script
# requires-python = ">=3.10"
# dependencies = ["datasets>=3", "huggingface_hub>=0.30"]
# ///
"""Assemble the published datasets from generated items, replay rows and documents, and check contamination.

    uv run competition/citeqa/build_datasets.py --items-dir data/citeqa --replay data/citeqa/replay.jsonl \
        --docs data/citeqa/docs.jsonl --splits data/citeqa/splits.json --out data/citeqa/release \
    uv run competition/citeqa/build_datasets.py --out data/citeqa/release --publish <hf-user>   # push, no rebuild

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
from common import build_messages, is_meta_question, read_jsonl  # noqa: E402

NGRAM = 13


def ngrams(text: str, n: int = NGRAM) -> set[tuple]:
    w = re.findall(r"[a-z0-9]+", text.lower())
    if len(w) < n:
        return {tuple(w)} if w else set()
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def read_jsonl_if_present(path: Path) -> list[dict]:
    """A split or the replay file may be absent: that reads as no rows."""
    return read_jsonl(path) if path.exists() else []


def eval_row(item: dict) -> dict:
    """An item as citeqa-eval stores it: nested fields as JSON strings, so every split shares one schema."""
    return {**item, "sections": json.dumps(item["sections"]), "verifier": json.dumps(item["verifier"])}


def card_fields(out: Path, user: str) -> dict:
    """The numbers the dataset cards quote, read from a built release."""
    report = json.loads((out / "report.json").read_text())
    sft = read_jsonl_if_present(out / "citeqa-sft.jsonl")
    writers = Counter(r["generator"] for r in sft if r["kind"].startswith("docqa"))
    replay = report["mix"].get("replay", 0) + sum(v for k, v in report["mix"].items() if k.startswith("replay-"))
    return {
        "sft_rows": report["sft_rows"],
        "doc_qa_rows": report["sft_rows"] - replay,
        "replay_rows": replay,
        "replay_pct": round(100 * replay / report["sft_rows"]),
        "n_docs": report["docs"],
        "dropped_overlap": report.get("dropped_ngram_overlap", 0),
        "writers": "; ".join(f"{name} ({n} rows)" for name, n in writers.most_common()),
        "eval_rows": report["eval_rows"].get("eval", 0),
        "test_rows": report["eval_rows"].get("test", 0),
        "fresh_rows": report["eval_rows"].get("fresh", 0),
        "sft_repo": f"https://huggingface.co/datasets/{user}/citeqa-sft",
    }


def publish(out: Path, user: str) -> None:
    """Push the release as private datasets, each with its card from cards/."""
    from datasets import Dataset, DatasetDict  # noqa: PLC0415 - only needed to publish
    from huggingface_hub import DatasetCard  # noqa: PLC0415

    fields = card_fields(out, user)
    evals = {s: read_jsonl_if_present(out / f"citeqa-eval-{s}.jsonl") for s in ("eval", "test", "fresh")}
    parts = {
        "citeqa-sft": DatasetDict({"train": Dataset.from_list(read_jsonl_if_present(out / "citeqa-sft.jsonl"))}),
        "citeqa-eval": DatasetDict({s: Dataset.from_list(r) for s, r in evals.items() if r}),
        "citeqa-docs": DatasetDict({"train": Dataset.from_list(read_jsonl_if_present(out / "citeqa-docs.jsonl"))}),
    }
    for name, data in parts.items():
        repo = f"{user}/{name}"
        data.push_to_hub(repo, private=True)
        card = DatasetCard.load(repo)  # keeps the dataset_info header push_to_hub wrote
        card.text = (Path(__file__).parent / "cards" / f"{name}.md").read_text().format(**fields)
        card.push_to_hub(repo)
        print(f"pushed {repo} (private)")


def publish_eval_split(out: Path, user: str, split: str) -> None:
    """Push one split of citeqa-eval from <out>/citeqa-eval-<split>.jsonl and refresh the card; other splits stay."""
    from datasets import Dataset  # noqa: PLC0415 - only needed to publish
    from huggingface_hub import DatasetCard  # noqa: PLC0415

    repo = f"{user}/citeqa-eval"
    Dataset.from_list(read_jsonl_if_present(out / f"citeqa-eval-{split}.jsonl")).push_to_hub(repo, split=split)
    card = DatasetCard.load(repo)
    card.text = (Path(__file__).parent / "cards" / "citeqa-eval.md").read_text().format(**card_fields(out, user))
    card.push_to_hub(repo)
    print(f"pushed split {split} of {repo}")


def add_eval_split(items: Path, out: Path, split: str) -> None:
    """Write <out>/citeqa-eval-<split>.jsonl from an item file and record its size in report.json."""
    rows = [eval_row(it) for it in read_jsonl_if_present(items)]
    (out / f"citeqa-eval-{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    report = json.loads((out / "report.json").read_text())
    report["eval_rows"][split] = len(rows)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({"split": split, "rows": len(rows)}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--items-dir", default="data/citeqa", help="holds train_items*.jsonl and {eval,test,fresh}_items.jsonl"
    )
    ap.add_argument("--replay", default="data/citeqa/replay.jsonl")
    ap.add_argument("--docs", default="data/citeqa/docs.jsonl")
    ap.add_argument("--splits", default="data/citeqa/splits.json")
    ap.add_argument("--replay-share", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default="data/citeqa/release")
    ap.add_argument("--publish", metavar="USER", help="push the built --out as private <USER>/citeqa-{sft,eval,docs}")
    ap.add_argument("--eval-split", help="with --add-items, write this split; with --publish, push only this split")
    ap.add_argument("--add-items", help="item file to add to the built release as the --eval-split split")
    args = ap.parse_args()
    if args.add_items:
        add_eval_split(Path(args.add_items), Path(args.out), args.eval_split)
        return
    if args.publish and args.eval_split:
        publish_eval_split(Path(args.out), args.publish, args.eval_split)
        return
    if args.publish:
        publish(Path(args.out), args.publish)
        return

    items_dir, out = Path(args.items_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = json.loads(Path(args.splits).read_text())
    held_docs = set(splits["eval"]) | set(splits["test"]) | set(splits["fresh"])
    held = {s: read_jsonl_if_present(items_dir / f"{s}_items.jsonl") for s in ("eval", "test", "fresh")}
    held_grams = set()
    for rows in held.values():
        for it in rows:
            held_grams |= ngrams(it["question"]) | ngrams(it["gold_answer"])

    stats = Counter()
    sft = []
    seen_questions = set()
    for it in (it for path in sorted(items_dir.glob("train_items*.jsonl")) for it in read_jsonl_if_present(path)):
        key = " ".join(re.findall(r"[a-z0-9]+", it["question"].lower()))
        if key in seen_questions:  # passes with other seeds can land on the same question
            stats["dropped_duplicate_question"] += 1
            continue
        seen_questions.add(key)
        if is_meta_question(it["question"]):
            stats["dropped_meta_question"] += 1
            continue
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
    replay = read_jsonl_if_present(Path(args.replay))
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

    eval_rows = {s: [eval_row(it) for it in rows] for s, rows in held.items() if rows}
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
        for d in read_jsonl_if_present(Path(args.docs))
    ]

    # the RL pool: train-document items no SFT row asked, so GRPO practises on questions the model has not seen
    grpo = []
    for it in read_jsonl_if_present(items_dir / "grpo_items.jsonl"):
        key = " ".join(re.findall(r"[a-z0-9]+", it["question"].lower()))
        if key in seen_questions or is_meta_question(it["question"]) or it["doc_id"] in held_docs:
            stats["grpo_dropped"] += 1
            continue
        seen_questions.add(key)
        grpo.append(it)

    for name, rows in [("citeqa-sft", sft), ("citeqa-docs", docs), ("citeqa-grpo-pool", grpo)]:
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
        "grpo_pool": len(grpo),
        **stats,
    }
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
