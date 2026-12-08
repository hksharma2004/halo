"""Build the static Hugging Face Space that hosts the citeqa writeup: one index.html and the Space README.

    uv run --no-project --with markdown python competition/citeqa/space/build_space.py --out /tmp/citeqa-space

The showcase answers are real outputs of the base and final models on the test split (eval seed 0), and each
quote's badge comes from the same verifier the eval uses.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
CITEQA = HERE.parent
sys.path.insert(0, str(CITEQA))
from common import CITATION_RE, check_response, is_refusal, read_jsonl  # noqa: E402

SHOWCASE = [
    ("django-81b7c63449-19-a-86368a", "The base model's quote drops the code formatting, so it is not word for word."),
    ("ftc-consumer-06d7f8fe2b-4-a-8d4c6b", "The base model pastes a whole passage; citeqa quotes the sentence it needs."),
    ("cdc-8859ef91cd-12-u-d2373a", "The sections never say which therapy, so citeqa declines instead of guessing."),
]
BARE_REF_RE = re.compile(r"\[S(\d+)\](?!\s*:)")
SPACE_README = """---
title: citeqa
emoji: 📑
colorFrom: blue
colorTo: gray
sdk: static
pinned: false
license: apache-2.0
short_description: A 4B model that quotes its sources word for word
---

The writeup for citeqa, made for the White Circle Halo Competition: Qwen3-4B-Instruct-2507 post-trained with
[Halo](https://github.com/whitecircle/halo) to answer only from the documents it is given, with a verbatim quote
after every claim. Model: [hksharma2004/citeqa-qwen3-4b-grpo-h1-wc](https://huggingface.co/hksharma2004/citeqa-qwen3-4b-grpo-h1-wc).
"""


def quotes(response: str, sections: list[dict]) -> list[dict]:
    """Each quote of a response with the verifier's verdict on it alone."""
    out = []
    for sid, span in CITATION_RE.findall(response):
        verdict = check_response(f'[S{sid}: "{span}"]', sections)
        out.append({"sid": f"S{sid}", "span": span.replace('\\"', '"'), "valid": verdict["n_valid"] == 1})
    return out


def answer(response: str, sections: list[dict]) -> dict:
    return {
        "text": response,
        "refusal": is_refusal(response),
        "quotes": quotes(response, sections),
        "bare_refs": [f"S{n}" for n in BARE_REF_RE.findall(response)],
    }


def showcase(results: Path, items: dict[str, dict]) -> list[dict]:
    base = {r["id"]: r for r in read_jsonl(results / "base/docqa/responses-seed0.jsonl")}
    final = {r["id"]: r for r in read_jsonl(results / "grpo-h1-wc/docqa/responses-seed0.jsonl")}
    rows = []
    for item_id, note in SHOWCASE:
        it = items[item_id]
        rows.append(
            {
                "question": it["question"],
                "source": it["source"],
                "url": it["url"],
                "license": it["license"],
                "answerable": it["answerable"],
                "note": note,
                "sections": [{"id": s["id"], "title": s["title"], "text": s["text"]} for s in it["sections"]],
                "base": answer(base[item_id]["response"], it["sections"]),
                "final": answer(final[item_id]["response"], it["sections"]),
            }
        )
    return rows


RUNS = {"base": ("base", "fresh-base"), "sft": ("sft", "fresh-sft"), "final": ("grpo-h1-wc", "fresh-h1-wc")}


def metrics(results: Path) -> dict:
    """Mean over the eval seeds of each model on the test and fresh splits."""

    def summary(tag: str) -> dict:
        return json.loads((results / tag / "docqa/metrics.json").read_text())["summary"]

    out = {}
    for model, (test, fresh) in RUNS.items():
        for split, tag in (("test", test), ("fresh", fresh)):
            s = summary(tag)
            out[f"{model}_{split}"] = {
                "grounded": s["grounded_accuracy"]["mean"],
                "halluc": s["hallucinated_citation_rate"]["mean"],
                "refusal_recall": s["refusal_recall"]["mean"],
            }
    return out


def headline(m: dict) -> dict:
    base, final, base_f, final_f = m["base_test"], m["final_test"], m["base_fresh"], m["final_fresh"]
    return {
        "final": f"{final['grounded']:.3f}",
        "gain": f"+{final['grounded'] - base['grounded']:.3f}",
        "final_halluc": f"{100 * final['halluc']:.1f}%",
        "halluc_drop": f"−{100 * (base['halluc'] - final['halluc']):.1f} pts",
        "final_fresh": f"{final_f['grounded']:.3f}",
        "fresh_gain": f"+{final_f['grounded'] - base_f['grounded']:.3f}",
    }


def writeup_html(path: Path) -> str:
    text = path.read_text()
    text = re.sub(r"\A# .*\n", "", text)  # the hero carries the title
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "toc"])
    return body


def build(out: Path, items_path: Path) -> None:
    items = {it["id"]: it for it in read_jsonl(items_path)}
    results = CITEQA / "results"
    page = (HERE / "template.html").read_text()
    page = page.replace("__WRITEUP__", writeup_html(CITEQA / "WRITEUP.md"))
    page = page.replace("__SHOWCASE_JSON__", json.dumps(showcase(results, items)).replace("</", "<\\/"))
    m = metrics(results)
    page = page.replace("__METRICS_JSON__", json.dumps(m))
    for key, value in headline(m).items():
        page = page.replace(f"__{key.upper()}__", value)
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(page)
    (out / "README.md").write_text(SPACE_README)
    print(f"wrote {out / 'index.html'} ({len(page):,} bytes)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--items", default="data/citeqa/test_items.jsonl", help="test items, for the showcase sections")
    args = ap.parse_args()
    build(Path(args.out), Path(args.items))


if __name__ == "__main__":
    main()
