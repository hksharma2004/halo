# /// script
# requires-python = ">=3.10"
# dependencies = ["pyyaml"]
# ///
"""Discover and scrape the source documents with Firecrawl, then section them.

    uv run competition/citeqa/scrape.py --out data/citeqa/docs.jsonl

Reads FIRECRAWL_API_KEY from the environment or ./.env. Resumable: URLs already in --out are skipped.
Each output line: {doc_id, source, url, license, license_url, title, scraped_at, sha256, sections:[{title,text}]}
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
from common import clean_markdown, sectionize, sha256  # noqa: E402
from llm_api import load_env  # noqa: E402

API = "https://api.firecrawl.dev/v2"
HERE = Path(__file__).parent

cache_dir = Path("data/citeqa/raw")


def fc(path: str, body: dict, retries: int = 4) -> dict:
    key = os.environ["FIRECRAWL_API_KEY"]
    req = urllib.request.Request(
        f"{API}/{path}",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            wait = 5 * 2**attempt
            print(f"  retry {path} in {wait}s: {e}", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def discover(src: dict) -> list[str]:
    inc = re.compile(src["include"])
    if src["discover"] == "sitemap":
        req = urllib.request.Request(src["seed"], headers={"User-Agent": "Mozilla/5.0 citeqa-builder"})
        with urllib.request.urlopen(req, timeout=60) as r:
            xml = r.read().decode()
        urls = re.findall(r"<loc>([^<]+)</loc>", xml)
    else:
        res = cached(
            f"map-{src['name']}", lambda: fc("map", {"url": src["seed"], "limit": 5000, "includeSubdomains": False})
        )
        links = res.get("links") or res.get("data", {}).get("links") or []
        urls = [x["url"] if isinstance(x, dict) else x for x in links]
    return sorted({u for u in urls if inc.match(u)})


def cached(name: str, fetch) -> dict:
    """Return the cached Firecrawl reply for `name`, calling `fetch` only on a miss: re-sectioning costs no credits."""
    path = cache_dir / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    res = fetch()
    path.write_text(json.dumps(res))
    return res


def scrape(url: str) -> dict | None:
    res = cached(
        sha256(url)[:20], lambda: fc("scrape", {"url": url, "formats": ["markdown"], "onlyMainContent": True})
    )
    data = res.get("data") or {}
    md = data.get("markdown") or ""
    meta = data.get("metadata") or {}
    if (meta.get("statusCode") or 200) >= 400 or len(md) < 1500:
        return None
    sections = sectionize(clean_markdown(md))
    total = sum(len(s["text"]) for s in sections)
    if len(sections) < 3 or total < 2000:
        return None
    if total > 90_000:  # keep documents to a size a 4B model sees in pieces anyway
        keep, acc = [], 0
        for s in sections:
            if acc + len(s["text"]) > 90_000:
                break
            keep.append(s)
            acc += len(s["text"])
        sections = keep
    return {"title": (meta.get("title") or url).strip(), "sections": sections}


def resection(out: Path) -> None:
    """Rebuild every document of `out` from its cached reply: no scrapes, no credits. Drops ones that now fail."""
    rows, dropped = [], 0
    for line in out.read_text().splitlines():
        row = json.loads(line)
        if not (cache_dir / f"{sha256(row['url'])[:20]}.json").exists():
            raise SystemExit(f"no cached reply for {row['url']}")
        doc = scrape(row["url"])
        if doc is None:
            dropped += 1
            continue
        row["sections"] = doc["sections"]
        row["sha256"] = sha256("\n".join(s["text"] for s in doc["sections"]))
        rows.append(row)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"re-sectioned {len(rows)} documents, dropped {dropped}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default=str(HERE / "sources.yaml"))
    ap.add_argument("--out", default="data/citeqa/docs.jsonl")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--oversample", type=float, default=1.3, help="scrape this many x `take`; some pages fail filters")
    ap.add_argument("--max-per-source", type=int, default=0, help="cap documents per source (a cheap trial run)")
    ap.add_argument("--cache", default="data/citeqa/raw", help="raw Firecrawl replies, reused on every rerun")
    ap.add_argument("--only", nargs="*", help="limit to these source names")
    ap.add_argument("--resection", action="store_true", help="re-section --out from the cache after a cleaning change")
    args = ap.parse_args()
    load_env()
    global cache_dir
    cache_dir = Path(args.cache)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path(args.sources).read_text())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.resection:
        resection(out)
        return
    have = {}
    if out.exists():
        for line in out.read_text().splitlines():
            d = json.loads(line)
            have.setdefault(d["source"], set()).add(d["url"])

    for src in cfg["sources"]:
        if args.only and src["name"] not in args.only:
            continue
        # fresh_pool is drawn from the same sources, so oversample to cover it too
        take = src["take"] + -(-cfg["fresh_pool"] * src["take"] // sum(s["take"] for s in cfg["sources"]))
        if args.max_per_source:
            take = min(take, args.max_per_source)
        done = have.get(src["name"], set())
        if len(done) >= take:
            print(f"{src['name']}: {len(done)} docs already, skip")
            continue
        urls = discover(src)
        rng_src = random.Random(f"{cfg['seed']}-{src['name']}")
        rng_src.shuffle(urls)
        queue = [u for u in urls if u not in done]
        budget = int((take - len(done)) * args.oversample) + 1
        print(f"{src['name']}: {len(urls)} candidates, need {take - len(done)}, at most {budget} scrapes")
        got = len(done)
        with ThreadPoolExecutor(args.workers) as ex, out.open("a") as f:
            # waves sized to what is still missing, so a source that yields well costs no extra scrapes
            while got < take and queue and budget > 0:
                wave = queue[: min(budget, take - got)]
                queue, budget = queue[len(wave) :], budget - len(wave)
                futs = {ex.submit(scrape, u): u for u in wave}
                for fut in as_completed(futs):
                    u = futs[fut]
                    try:
                        doc = fut.result()
                    except Exception as e:  # noqa: BLE001
                        print(f"  fail {u}: {e}", file=sys.stderr)
                        continue
                    if doc is None or got >= take:
                        continue
                    body = "\n".join(s["text"] for s in doc["sections"])
                    row = {
                        "doc_id": f"{src['name']}-{sha256(u)[:10]}",
                        "source": src["name"],
                        "url": u,
                        "license": src["license"],
                        "license_url": src["license_url"],
                        "title": doc["title"],
                        "scraped_at": datetime.now(UTC).isoformat(timespec="seconds"),
                        "sha256": sha256(body),
                        "sections": doc["sections"],
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    got += 1
        print(f"{src['name']}: {got}/{take}")


if __name__ == "__main__":
    main()
