"""Score a model on cited document QA. Deterministic metrics only; no API key, no network beyond the model download.

    python competition/citeqa/evaluate.py --model Qwen/Qwen3-4B-Instruct-2507 --backend vllm \
        --data <hf-dataset-id>@eval --seeds 0 1 2 --out /tmp/citeqa-eval

--data takes a Hub dataset (`repo@split`) or a local .jsonl. An item needs only `question`, `sections`
([{title, text}] or [{id, title, text}]), `answerable` and `gold_answer`, so hand-written items score too.

Headline: grounded_accuracy, the share of items handled correctly: an answerable item answered with every
citation valid (span found word for word in the cited section) and the gold answer's tokens at least 60%
present; an unanswerable item answered with exactly the refusal line.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import answer_text, build_messages, check_response, gold_recall, token_f1  # noqa: E402
from generation import Sampling, build_backend  # noqa: E402

GOLD_RECALL_BAR = 0.6


def load_items(spec: str, limit: int) -> list[dict]:
    if spec.endswith(".jsonl"):
        items = [json.loads(x) for x in Path(spec).read_text().splitlines() if x.strip()]
    else:
        from datasets import load_dataset  # noqa: PLC0415 - in both Halo images; unused for local files

        repo, _, split = spec.partition("@")
        items = list(load_dataset(repo, split=split or "eval"))
    for it in items:
        if isinstance(it["sections"], str):
            it["sections"] = json.loads(it["sections"])
        for j, s in enumerate(it["sections"]):
            s.setdefault("id", f"S{j + 1}")
    return items[:limit] if limit else items


def score_item(item: dict, response: str, n_tokens: int) -> dict:
    c = check_response(response, item["sections"])
    ans = answer_text(response)
    if item["answerable"]:
        recall = gold_recall(ans, item["gold_answer"])
        correct = (not c["refusal"]) and c["all_valid"] and recall >= GOLD_RECALL_BAR
        f1 = 0.0 if c["refusal"] else token_f1(ans, item["gold_answer"])
    else:
        recall, f1, correct = 0.0, 0.0, c["refusal"]
    return {**c, "gold_recall": recall, "f1": f1, "correct": correct, "output_tokens": n_tokens}


def aggregate(items: list[dict], scores: list[dict]) -> dict:
    ans = [s for it, s in zip(items, scores, strict=False) if it["answerable"]]
    una = [s for it, s in zip(items, scores, strict=False) if not it["answerable"]]
    answered = [s for s in scores if not s["refusal"]]
    refused = [(it, s) for it, s in zip(items, scores, strict=False) if s["refusal"]]
    n_cites = sum(s["n_citations"] for s in scores)

    def mean(xs):
        xs = list(xs)
        return sum(xs) / len(xs) if xs else 0.0

    return {
        "grounded_accuracy": mean(s["correct"] for s in scores),
        "citation_validity": mean(s["all_valid"] for s in answered),
        "hallucinated_citation_rate": (sum(s["n_hallucinated"] for s in scores) / n_cites) if n_cites else 0.0,
        "claim_coverage": mean(s["claim_coverage"] for s in answered),
        "refusal_precision": mean(not it["answerable"] for it, _ in refused) if refused else 0.0,
        "refusal_recall": mean(s["refusal"] for s in una),
        "answer_f1": mean(s["f1"] for s in ans),
        "answerable_accuracy": mean(s["correct"] for s in ans),
        "output_tokens": mean(s["output_tokens"] for s in scores),
        "n_items": len(items),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision")
    ap.add_argument("--adapter", help="LoRA adapter directory or Hub id, applied on top of --model")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf", "server"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--out", required=True, help="directory for metrics.json and per-item responses")
    args = ap.parse_args()

    items = load_items(args.data, args.limit)
    backend = build_backend(args.backend, args.model, args.revision, args.adapter)
    convs = [{"messages": build_messages(it["sections"], it["question"])} for it in items]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    per_seed = {}
    for seed in args.seeds:
        gens = backend.generate(convs, Sampling(max_tokens=args.max_tokens, seed=seed))
        scores = [score_item(it, g[0][0], g[0][1]) for it, g in zip(items, gens, strict=False)]
        per_seed[seed] = aggregate(items, scores)
        with (out / f"responses-seed{seed}.jsonl").open("w") as f:
            for it, g, s in zip(items, gens, scores, strict=False):
                f.write(json.dumps({"id": it.get("id"), "response": g[0][0], **s}, ensure_ascii=False) + "\n")
        print(f"seed {seed}: " + json.dumps({k: round(v, 4) for k, v in per_seed[seed].items()}), file=sys.stderr)

    keys = [k for k in next(iter(per_seed.values())) if k != "n_items"]
    summary = {
        k: {
            "mean": statistics.fmean(m[k] for m in per_seed.values()),
            "std": statistics.pstdev(m[k] for m in per_seed.values()),
        }
        for k in keys
    }
    result = {
        "model": args.model,
        "revision": args.revision,
        "adapter": args.adapter,
        "backend": args.backend,
        "data": args.data,
        "n_items": len(items),
        "seeds": args.seeds,
        "summary": summary,
        "per_seed": per_seed,
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: round(v["mean"], 4) for k, v in summary.items()}))


if __name__ == "__main__":
    main()
