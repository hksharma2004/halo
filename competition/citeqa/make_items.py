# /// script
# requires-python = ">=3.10"
# ///
"""Turn documents into cited QA items. Builds training rows and eval items, and is the generator judges use
to write fresh items from any new document.

    # training/eval data from our splits
    python competition/citeqa/make_items.py --docs data/citeqa/docs.jsonl --splits data/citeqa/splits.json \
        --split train --per-doc 6 --out data/citeqa/train_items.jsonl

    # fresh items from any document (a markdown/text file or a URL already scraped to markdown)
    python competition/citeqa/make_items.py --file my_doc.md --per-doc 10 --out fresh.jsonl

Item fields (an eval item needs only question, sections, answerable, gold_answer; the rest is provenance):
    id, doc_id, source, url, license, question, sections:[{id,title,text}], answerable, gold_answer,
    gold_sections, response (verified reference answer), generator, verifier

Writers come from --providers (llm_api.PROVIDERS: key, base URL and model per provider from the environment).
A judge with one provider's key passes --providers nebius:1. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import zip_longest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import (  # noqa: E402
    CITATION_RE,
    REFUSAL,
    build_messages,
    check_response,
    clean_markdown,
    gold_recall,
    is_meta_question,
    norm,
    rank_sections,
    read_jsonl,
    render_sections,
    sectionize,
    sha256,
)
from llm_api import chat, load_env, model_name, usage  # noqa: E402

K_SECTIONS = 5  # sections shown per item
HARD_K_SECTIONS = 7  # --hard: more close distractors per item, inside the same context budget
MAX_CONTEXT_CHARS = 14_000
UNANSWERABLE_SHARE = 0.20
SPAN_ANSWER_BAR = 0.5


def parse_json(text: str) -> dict | None:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


QUESTION_PROMPT = """You write one question for a reading-comprehension test. The reader will see several sections of a
document and must answer with exact quotes.

Section title: {title}
Section text:
\"\"\"
{text}
\"\"\"

Write a question that:
- can be answered fully from this section alone, with a specific fact (a value, name, condition, step, limit, reason);
- a person who reads the document would realistically ask; no "according to the section" phrasing;
- cannot be answered from general knowledge alone;
- is about the subject matter, never about the web page itself (update dates, links, menus, related pages);
- {style}

Then give a short gold answer (at most 15 words) and 1-2 supporting quotes copied character for character
from the section text (each 6-40 words, no ellipses, no double-quote characters inside).

Reply with JSON only: {{"question": "...", "gold_answer": "...", "quotes": ["..."]}}"""

STYLES = [
    "asks for a single concrete fact",
    "asks how or when something happens (a condition or a step)",
    "asks why something is done or what happens if it is not",
    "asks for a specific number, default value, or limit if the section has one; otherwise a concrete fact",
    "is phrased the way a user with a practical problem would ask it",
]

# --hard: questions whose answer joins two details of the section or turns on an exception, the kind a reader
# answers wrongly from a skim or from a neighbouring section on the same subject
HARD_STYLES = [
    "needs two separate details of the section joined together (for example a condition and its consequence)",
    "asks about an exception, edge case, or what does NOT apply, stated in the section",
    "asks for a specific number, default, or limit together with the unit or the condition it holds under",
    "asks how two options, modes, or versions described in the section differ on one specific point",
    "is phrased as a practical problem whose fix is a specific step or setting the section states",
]

ANSWER_PROMPT_SUFFIX = """

Write the answer now. Answer in 1-3 sentences. After each claim put a citation [S<n>: "<exact span>"] whose span is
copied word for word from that section (6-40 words, no ellipses). Cite only the sections shown."""

CHECK_PROMPT = """Sections:
{ctx}

Question: {question}

Can the question be answered from these sections? A partial or related mention does not count: the specific
fact asked for must be stated. Reply with one word: YES or NO."""


def make_context(
    doc_sections: list[dict], gold_idx: int, question: str, answerable: bool, rng: random.Random, k: int = K_SECTIONS
):
    ranked = [i for i in rank_sections(question, doc_sections) if i != gold_idx]
    picked = [gold_idx] if answerable else []
    total = len(doc_sections[gold_idx]["text"]) if answerable else 0
    for i in ranked:
        if len(picked) >= k:
            break
        n = len(doc_sections[i]["text"])
        if total + n > MAX_CONTEXT_CHARS:
            continue
        picked.append(i)
        total += n
    rng.shuffle(picked)
    secs = [
        {"id": f"S{j + 1}", "title": doc_sections[i]["title"], "text": doc_sections[i]["text"]}
        for j, i in enumerate(picked)
    ]
    gold = [f"S{j + 1}" for j, i in enumerate(picked) if i == gold_idx]
    return secs, gold


def item_for(
    doc: dict, gold_idx: int, answerable: bool, seed: int, provider: str, checkers: list[str], hard: bool = False
) -> dict | None:
    """Build one verified item with `provider` writing it; every provider in `checkers` must agree an unanswerable
    item is unanswerable. `hard` draws from HARD_STYLES and shows HARD_K_SECTIONS sections."""
    rng = random.Random(seed)
    sec = doc["sections"][gold_idx]
    q = parse_json(
        chat(
            provider,
            [
                {
                    "role": "user",
                    "content": QUESTION_PROMPT.format(
                        title=sec["title"], text=sec["text"][:6000], style=rng.choice(HARD_STYLES if hard else STYLES)
                    ),
                }
            ],
        )
    )
    if not q or not q.get("question") or not q.get("gold_answer") or is_meta_question(q["question"]):
        return None
    quotes = [x for x in q.get("quotes", []) if isinstance(x, str)]
    if not quotes or not all(norm(x) in norm(sec["text"]) for x in quotes):
        return None  # question generator invented its support: drop
    k = HARD_K_SECTIONS if hard else K_SECTIONS
    secs, gold = make_context(doc["sections"], gold_idx, q["question"], answerable, rng, k)
    if len(secs) < 2:
        return None

    if answerable:
        response = None
        for t in (0.3, 0.7):
            msgs = build_messages(secs, q["question"])
            msgs[-1]["content"] += ANSWER_PROMPT_SUFFIX
            r = chat(provider, msgs, temperature=t, max_tokens=400).strip()
            c = check_response(r, secs)
            cites = CITATION_RE.findall(r)
            cited = {f"S{sid}" for sid, _ in cites}
            # the quotes themselves must carry the answer, not just sit near it
            spans_hold_answer = gold_recall(" ".join(span for _, span in cites), q["gold_answer"]) >= SPAN_ANSWER_BAR
            if (
                not c["refusal"]
                and c["all_valid"]
                and c["claim_coverage"] >= 0.99
                and cited & set(gold)
                and spans_hold_answer
            ):
                response, verdict = r, c
                break
        if response is None:
            return None
    else:
        check = [{"role": "user", "content": CHECK_PROMPT.format(ctx=render_sections(secs), question=q["question"])}]
        votes = {c: chat(c, check, temperature=0.0, max_tokens=16).strip().upper() for c in checkers}
        if not all(v.startswith("NO") for v in votes.values()):
            return None  # the answer leaks through another section: not a valid unanswerable item
        response, verdict = REFUSAL, {"refusal": True, "unanswerable_votes": votes}

    return {
        "id": f"{doc['doc_id']}-{gold_idx}-{'a' if answerable else 'u'}-{sha256(q['question'])[:6]}",
        "doc_id": doc["doc_id"],
        "source": doc.get("source", "user"),
        "url": doc.get("url", ""),
        "license": doc.get("license", ""),
        "question": q["question"].strip(),
        "sections": secs,
        "answerable": answerable,
        "gold_answer": q["gold_answer"].strip() if answerable else REFUSAL,
        "gold_sections": gold,
        "support_quotes": quotes,
        "response": response,
        "generator": f"{provider}: {model_name(provider)}",
        "verifier": verdict,
    }


def doc_from_file(path: str) -> dict:
    text = Path(path).read_text()
    return {
        "doc_id": f"file-{sha256(text)[:10]}",
        "source": "user",
        "url": path,
        "license": "user-supplied",
        "sections": sectionize(clean_markdown(text)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs")
    ap.add_argument("--splits")
    ap.add_argument("--split", choices=["train", "eval", "test", "fresh"])
    ap.add_argument("--file", nargs="*", help="markdown/text documents to build fresh items from")
    ap.add_argument("--per-doc", type=int, default=6)
    ap.add_argument("--limit-docs", type=int, default=0)
    ap.add_argument("--unanswerable", type=float, default=UNANSWERABLE_SHARE)
    ap.add_argument(
        "--providers",
        default="nebius:0.7,openrouter:0.3",
        help="writers and their shares; every listed provider also votes on unanswerable items",
    )
    ap.add_argument("--hard", action="store_true", help="harder question styles and more distractor sections")
    ap.add_argument(
        "--skip-items", nargs="*", default=[], help="item files whose (doc, section, kind) slots are not built again"
    )
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    load_env()

    if args.file:
        docs = [doc_from_file(p) for p in args.file]
    else:
        ids = set(json.loads(Path(args.splits).read_text())[args.split])
        docs = [d for d in read_jsonl(args.docs) if d["doc_id"] in ids]
    docs.sort(key=lambda d: d["doc_id"])
    if args.limit_docs:  # take sources in turn so a small run still covers all of them
        by_source: dict[str, list[dict]] = {}
        for d in docs:
            by_source.setdefault(d["source"], []).append(d)
        docs = [d for group in zip_longest(*by_source.values()) for d in group if d][: args.limit_docs]

    mix = [(name, float(share)) for name, share in (x.split(":") for x in args.providers.split(","))]
    checkers = [name for name, _ in mix]
    rng = random.Random(args.seed)
    jobs = []
    for d in docs:
        cands = [i for i, s in enumerate(d["sections"]) if 300 <= len(s["text"]) <= 6000]
        rng.shuffle(cands)
        for i in cands[: args.per_doc]:
            writer = rng.choices([n for n, _ in mix], weights=[w for _, w in mix])[0]
            jobs.append((d, i, rng.random() >= args.unanswerable, rng.randrange(1 << 30), writer))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"].rsplit("-", 1)[0] for path in args.skip_items for r in read_jsonl(path)}
    if out.exists():
        done |= {r["id"].rsplit("-", 1)[0] for r in read_jsonl(out)}
    jobs = [j for j in jobs if f"{j[0]['doc_id']}-{j[1]}-{'a' if j[2] else 'u'}" not in done]
    print(f"{len(docs)} docs, {len(jobs)} items to build", file=sys.stderr)

    ok = 0
    with ThreadPoolExecutor(args.workers) as ex, out.open("a") as f:
        futs = [ex.submit(item_for, d, i, a, s, w, checkers, args.hard) for d, i, a, s, w in jobs]
        for n, fut in enumerate(as_completed(futs), 1):
            try:
                it = fut.result()
            except Exception as e:  # noqa: BLE001
                print(f"  fail: {e}", file=sys.stderr)
                continue
            if it:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
                f.flush()
                ok += 1
            if n % 25 == 0:
                print(f"  {n}/{len(jobs)} done, {ok} kept", file=sys.stderr)
    print(f"kept {ok}/{len(jobs)}", file=sys.stderr)
    print("tokens billed: " + json.dumps({k: dict(v) for k, v in usage.items() if v}), file=sys.stderr)


if __name__ == "__main__":
    main()
