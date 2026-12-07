# /// script
# requires-python = ">=3.10"
# dependencies = ["pyyaml"]
# ///
"""Split documents by document (never by item): fresh pool first, then train/eval/test, stratified by source.

    uv run competition/citeqa/split.py --docs data/citeqa/docs.jsonl --out data/citeqa/splits.json

Also drops near-duplicate documents (same body hash, or same title within a source) before splitting.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
from common import read_jsonl  # noqa: E402

HERE = Path(__file__).parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default=str(HERE / "sources.yaml"))
    ap.add_argument("--docs", default="data/citeqa/docs.jsonl")
    ap.add_argument("--out", default="data/citeqa/splits.json")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.sources).read_text())
    docs = read_jsonl(args.docs)

    seen_hash, seen_title, keep = set(), set(), []
    for d in sorted(docs, key=lambda d: d["doc_id"]):
        key_t = (d["source"], d["title"].lower())
        if d["sha256"] in seen_hash or key_t in seen_title:
            continue
        seen_hash.add(d["sha256"])
        seen_title.add(key_t)
        keep.append(d)

    by_src = defaultdict(list)
    for d in keep:
        by_src[d["source"]].append(d["doc_id"])
    rng = random.Random(cfg["seed"])
    for ids in by_src.values():
        rng.shuffle(ids)

    # fresh pool: round-robin across sources so it covers every domain
    fresh, srcs = [], sorted(by_src)
    while len(fresh) < cfg["fresh_pool"] and any(by_src.values()):
        for s in srcs:
            if by_src[s] and len(fresh) < cfg["fresh_pool"]:
                fresh.append(by_src[s].pop())

    split = {"train": [], "eval": [], "test": [], "fresh": fresh}
    fr = cfg["split"]
    for s in srcs:
        ids = by_src[s]
        n_eval = round(len(ids) * fr["eval"])
        n_test = round(len(ids) * fr["test"])
        split["eval"] += ids[:n_eval]
        split["test"] += ids[n_eval : n_eval + n_test]
        split["train"] += ids[n_eval + n_test :]

    Path(args.out).write_text(json.dumps(split, indent=1))
    print({k: len(v) for k, v in split.items()}, f"(dropped {len(docs) - len(keep)} duplicates)")


if __name__ == "__main__":
    main()
