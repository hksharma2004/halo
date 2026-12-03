"""A pure-Python subset of IFEval's verifiable instructions (google/IFEval), for the general-ability check.

Instructions that need extra packages (language detection, sentence splitting by nltk) are left out; prompts
carrying one are skipped, and the count of scored prompts is reported with the score.
"""

from __future__ import annotations

import json
import re


def _words(t: str) -> list[str]:
    return re.findall(r"\b\w+\b", t)


def _cmp(n: int, rel: str, target: int) -> bool:
    return n < target if rel == "less than" else n >= target


def _sentences(t: str) -> int:
    return len([s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s])


def _json_ok(t: str) -> bool:
    t = t.strip().removeprefix("```json").removeprefix("```JSON").removeprefix("```").removesuffix("```").strip()
    try:
        json.loads(t)
        return True
    except ValueError:
        return False


CHECKS = {
    "punctuation:no_comma": lambda r, k: "," not in r,
    "change_case:english_lowercase": lambda r, k: r == r.lower() and any(c.isalpha() for c in r),
    "change_case:english_capital": lambda r, k: r == r.upper() and any(c.isalpha() for c in r),
    "change_case:capital_word_frequency": lambda r, k: _cmp(
        len([w for w in _words(r) if w.isupper()]), k["capital_relation"], k["capital_frequency"]
    ),
    "length_constraints:number_words": lambda r, k: _cmp(len(_words(r)), k["relation"], k["num_words"]),
    "length_constraints:number_sentences": lambda r, k: _cmp(_sentences(r), k["relation"], k["num_sentences"]),
    "length_constraints:number_paragraphs": lambda r, k: (
        len([p for p in re.split(r"\s?\*\*\*\s?", r) if p.strip()]) == k["num_paragraphs"]
    ),
    "detectable_format:number_bullet_lists": lambda r, k: (
        len(re.findall(r"^\s*[\*\-]\s", r, flags=re.M)) == k["num_bullets"]
    ),
    "detectable_format:json_format": lambda r, k: _json_ok(r),
    "detectable_format:title": lambda r, k: re.search(r"<<[^\n]+>>", r) is not None,
    "detectable_format:number_highlighted_sections": lambda r, k: (
        len(re.findall(r"\*[^\n\*]+\*", r)) >= k["num_highlights"]
    ),
    "detectable_format:multiple_sections": lambda r, k: (
        len(re.split(rf"\s?{re.escape(k['section_spliter'])}\s?\d+\s?", r)) - 1 >= k["num_sections"]
    ),
    "detectable_format:constrained_response": lambda r, k: any(
        o in r for o in ("My answer is yes.", "My answer is no.", "My answer is maybe.")
    ),
    "startend:end_checker": lambda r, k: r.strip().strip('"').lower().endswith(k["end_phrase"].strip().lower()),
    "startend:quotation": lambda r, k: len(r.strip()) > 1 and r.strip()[0] == '"' and r.strip()[-1] == '"',
    "keywords:existence": lambda r, k: all(re.search(re.escape(w), r, flags=re.I) for w in k["keywords"]),
    "keywords:forbidden_words": lambda r, k: (
        not any(re.search(r"\b" + re.escape(w) + r"\b", r, flags=re.I) for w in k["forbidden_words"])
    ),
    "keywords:frequency": lambda r, k: _cmp(
        len(re.findall(re.escape(k["keyword"]), r, flags=re.I)), k["relation"], k["frequency"]
    ),
    "keywords:letter_frequency": lambda r, k: _cmp(
        r.lower().count(k["letter"].lower()), k["let_relation"], k["let_frequency"]
    ),
    "detectable_content:postscript": lambda r, k: (
        re.search(r"\s*" + re.escape(k["postscript_marker"]).replace(r"\.", r"\.?") + r".*$", r, flags=re.I | re.M)
        is not None
    ),
    "detectable_content:number_placeholders": lambda r, k: len(re.findall(r"\[.*?\]", r)) >= k["num_placeholders"],
    "combination:repeat_prompt": lambda r, k: r.strip().lower().startswith(k["prompt_to_repeat"].strip().lower()),
    "combination:two_responses": lambda r, k: (lambda p: len(p) == 2 and p[0].strip() != p[1].strip())(
        [x for x in r.split("******") if x.strip()]
    ),
}


def is_supported(instruction_ids: list[str]) -> bool:
    return all(i in CHECKS for i in instruction_ids)


def follows_all(response: str, instruction_ids: list[str], kwargs: list[dict]) -> bool:
    """Strict prompt-level accuracy: every instruction of the prompt holds."""
    for iid, kw in zip(instruction_ids, kwargs, strict=False):
        kw = {a: b for a, b in (kw or {}).items() if b is not None}
        try:
            if not CHECKS[iid](response, kw):
                return False
        except (KeyError, TypeError):
            return False
    return True
