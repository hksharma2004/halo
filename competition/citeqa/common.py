"""Shared pieces of the cited document-QA project: sectioning, prompt format, citation parsing and checks.

Standard library only, so the eval can import it inside the public Halo images without installing anything;
`load_hub_rows` imports `datasets` only when the rows are not already cached.

Answer format the model is trained to produce:
    <claim> [S3: "exact span copied from section S3"]
and, when the provided sections do not contain the answer, exactly REFUSAL.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

REFUSAL = "Not found in the provided documents."

SYSTEM_PROMPT = (
    "You answer questions using only the provided document sections.\n"
    "Rules:\n"
    '1. Support every claim with a citation of the form [S<n>: "<exact span>"], where the span is copied '
    "word for word from section S<n>.\n"
    "2. Quote only text that appears in that section. Never cite a section that was not provided.\n"
    "3. Be concise: answer the question directly, without preamble.\n"
    f'4. If the sections do not contain the answer, reply exactly: "{REFUSAL}"'
)

CITATION_RE = re.compile(r'\[S(\d+):\s*"((?:[^"\\]|\\.)+)"\]')
_WS = re.compile(r"\s+")
_QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", " ": " "})
_TOKEN = re.compile(r"[a-z0-9]+")
MIN_SPAN_CHARS = 12


def read_jsonl(path: str | Path) -> list[dict]:
    """Rows of a JSONL file. Splits on "\\n" only: `str.splitlines` also breaks on U+2028 and U+0085 inside strings."""
    return [json.loads(x) for x in Path(path).read_text().split("\n") if x.strip()]


def load_hub_rows(repo: str, split: str, revision: str | None = None, config: str | None = None) -> list[dict]:
    """Rows of one split of a Hub dataset, as plain dicts.

    With CITEQA_HUB_CACHE set, a JSONL copy under it is read when present and written when not: the vLLM image
    has no `datasets`, so a CPU job in the training image fills the cache before any vLLM job reads it.
    """
    cache = os.environ.get("CITEQA_HUB_CACHE")
    path = Path(cache, repo, f"{config or 'default'}-{split}-{revision or 'main'}.jsonl") if cache else None
    if path is not None and path.exists():
        return read_jsonl(path)
    from datasets import load_dataset  # noqa: PLC0415 - absent from the vLLM image, which reads the cache

    rows = list(load_dataset(repo, config, split=split, revision=revision))
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))  # escaped: U+2028 would split a line
        tmp.replace(path)
    return rows


# ---------------------------------------------------------------------------------------------------------
# Text normalisation and sectioning
# ---------------------------------------------------------------------------------------------------------


def norm(text: str) -> str:
    return _WS.sub(" ", text.translate(_QUOTES)).strip()


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_HEADING = re.compile(r"^(#{1,4})\s+(.*\S)\s*#*\s*$")
_MD_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|])")
_TITLE_NOISE = re.compile(r"\s*(Heading self-link|¶|\\?#)\s*$")
# page stamps and link teasers: true of the web page, not of what the document says
_PAGE_STAMP = re.compile(
    r"^\W*(updated|reviewed|last updated|last reviewed|page last reviewed|content source|published)\b.{0,80}$"
    r"|visit link for details",
    re.IGNORECASE | re.MULTILINE,
)
_BOILERPLATE_TITLES = {
    "navigation",
    "keyboard shortcuts",
    "getting help",
    "table of contents",
    "contents",
    "on this page",
    "related",
    "related pages",
    "feedback",
    "share",
    "menu",
    "footer",
    "search",
}
_BOILERPLATE_PREFIXES = (
    "submit correction",
    "report a problem",
    "sponsored",
    "corporate members",
    "support django",
    "was this page helpful",
    "last updated",
    "page last reviewed",
    "sources",
    "related links",
)
_TOC_ENTRY = re.compile(r"\d+\.\d+(\.\d+)*\.?\s?[A-Z]")


def clean_markdown(md: str) -> str:
    """Drop images, link targets and page stamps, keep link text, undo markdown escapes; collapse blank-line runs."""
    md = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", md)
    md = _LINK.sub(r"\1", md)
    md = re.sub(r"<[^>\n]+>", "", md)  # stray inline html
    md = _MD_ESCAPE.sub(r"\1", md)
    md = md.replace("\u00a0", " ")
    md = "\n".join(x for x in md.splitlines() if not _PAGE_STAMP.search(x))
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md.strip()


def clean_title(title: str) -> str:
    title = title.replace("**", "").replace("__", "").strip()
    while True:
        cleaned = _TITLE_NOISE.sub("", title).strip()
        if cleaned == title:
            return cleaned
        title = cleaned


def is_navigation(title: str, body: str) -> bool:
    """A menu, table of contents or site chrome rather than document content."""
    t = title.lower()
    if t in _BOILERPLATE_TITLES or t.startswith(_BOILERPLATE_PREFIXES):
        return True
    lines = [x.strip() for x in body.splitlines() if x.strip()]
    if not lines:
        return True
    short_items = sum(1 for x in lines if re.match(r"^([-*+]|\d+\.)\s", x) and len(x.split()) <= 6)
    words = len(body.split())
    if short_items / len(lines) >= 0.6 and words < 200:
        return True
    return len(_TOC_ENTRY.findall(body)) >= 3 and words < 120


def sectionize(md: str, min_chars: int = 200, max_chars: int = 3500) -> list[dict]:
    """Split markdown into titled sections on #..#### headings.

    Tiny sections merge into the previous one; long ones split on paragraph boundaries.
    """
    raw: list[list] = []  # [title, lines]
    title = "Introduction"
    lines: list[str] = []
    in_code = False
    for line in md.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        m = None if in_code else _HEADING.match(line)
        if m:
            if "\n".join(lines).strip():
                raw.append([title, lines])
            title, lines = clean_title(m.group(2)), []
        else:
            lines.append(line)
    if "\n".join(lines).strip():
        raw.append([title, lines])

    merged: list[tuple[str, str]] = []
    for t, ls in raw:
        body = "\n".join(ls).strip()
        if is_navigation(t, body):
            continue
        if merged and len(body) < min_chars:
            pt, pb = merged[-1]
            merged[-1] = (pt, f"{pb}\n\n{t}\n{body}".strip())
        else:
            merged.append((t, body))

    out: list[tuple[str, str]] = []
    for t, body in merged:
        if len(body) <= max_chars:
            out.append((t, body))
            continue
        part, n = [], 1
        for para in body.split("\n\n"):
            if part and len("\n\n".join(part)) + len(para) > max_chars:
                out.append((f"{t} (part {n})", "\n\n".join(part)))
                part, n = [], n + 1
            part.append(para)
        if part:
            out.append((f"{t} (part {n})" if n > 1 else t, "\n\n".join(part)))

    return [{"title": t, "text": b} for t, b in out if len(b) >= 120]


# ---------------------------------------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------------------------------------


def render_sections(sections: list[dict]) -> str:
    """sections: [{"id": "S1", "title": ..., "text": ...}, ...]"""
    return "\n\n".join(f"[{s['id']}] {s['title']}\n{s['text']}" for s in sections)


def build_messages(sections: list[dict], question: str) -> list[dict]:
    user = f"Document sections:\n\n{render_sections(sections)}\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


# ---------------------------------------------------------------------------------------------------------
# Citation checks
# ---------------------------------------------------------------------------------------------------------


_META_QUESTION = re.compile(
    r"\b(this|the) (web ?)?page\b|\baccording to the (document|section|text|page|documentation)\b", re.IGNORECASE
)


def is_meta_question(question: str) -> bool:
    """A question about the page or that leans on "according to the document" rather than asking about the subject."""
    return bool(_META_QUESTION.search(question))


def is_refusal(response: str) -> bool:
    return norm(response).rstrip(".").lower() == REFUSAL.rstrip(".").lower()


def check_response(response: str, sections: list[dict]) -> dict:
    """Deterministic checks of one response against the sections it was given."""
    by_id = {s["id"].upper(): norm(s["text"]) for s in sections}
    cites = CITATION_RE.findall(response)
    valid = 0
    hallucinated = 0
    for sid, span in cites:
        text = by_id.get(f"S{sid}")
        span_n = norm(span.replace('\\"', '"'))
        if text is not None and len(span_n) >= MIN_SPAN_CHARS and span_n in text:
            valid += 1
        else:
            hallucinated += 1
    # claim coverage: share of sentences (outside citations) that carry at least one citation
    stripped = CITATION_RE.sub("\u0000", response)
    sents = [s for s in re.split(r"(?<=[.!?])\s+|\n+", stripped) if _TOKEN.search(s.lower().replace("\u0000", ""))]
    covered = sum(1 for s in sents if "\u0000" in s)
    # a sentence that ends right before its citation: "... claim. [S1: ...]" -> citation lands in next chunk
    lone = sum(1 for s in sents if s.strip() == "\u0000")
    n_claims = max(len(sents) - lone, 0)
    return {
        "refusal": is_refusal(response),
        "n_citations": len(cites),
        "n_valid": valid,
        "n_hallucinated": hallucinated,
        "all_valid": len(cites) > 0 and hallucinated == 0,
        "claim_coverage": (min(covered, n_claims) / n_claims) if n_claims else 0.0,
    }


def answer_text(response: str) -> str:
    """The response with citations removed, for token-F1 against a short gold answer."""
    return norm(CITATION_RE.sub(" ", response))


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def token_f1(pred: str, gold: str) -> float:
    p, g = tokens(pred), tokens(gold)
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if not common:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def gold_recall(pred: str, gold: str) -> float:
    """Share of gold-answer tokens present in the prediction (forgiving of longer, correct answers)."""
    g = tokens(gold)
    if not g:
        return 0.0
    common = sum((Counter(tokens(pred)) & Counter(g)).values())
    return common / len(g)


# ---------------------------------------------------------------------------------------------------------
# Lexical retrieval inside one document (for distractors and hard negatives)
# ---------------------------------------------------------------------------------------------------------


def rank_sections(query: str, sections: list[dict]) -> list[int]:
    """Indices of `sections` ranked by BM25 against `query`."""
    docs = [tokens(s["title"] + " " + s["text"]) for s in sections]
    n = len(docs)
    avg = sum(map(len, docs)) / max(n, 1)
    df = Counter(t for d in docs for t in set(d))
    q = tokens(query)
    scores = []
    for i, d in enumerate(docs):
        tf = Counter(d)
        s = 0.0
        for t in q:
            if t not in tf:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * tf[t] * 2.2 / (tf[t] + 1.2 * (0.25 + 0.75 * len(d) / max(avg, 1)))
        scores.append((s, i))
    return [i for _, i in sorted(scores, key=lambda x: -x[0])]
