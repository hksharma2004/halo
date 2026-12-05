"""Offline GRPO data: sample completions from the SFT model, score each with the citation verifier, then merge the
White Circle policy score that `halo run score-offline-grpo` writes.

    # 1. in the vLLM image: K completions per prompt, verifier reward attached
    python competition/citeqa/grpo_data.py sample --model <sft model> --items train_items.jsonl --out rows.jsonl
    # 2. in the training image: White Circle score (rewards = the policy term only)
    halo run score-offline-grpo competition/citeqa/configs/whitecircle-score.yaml --input rows.jsonl --output wc.jsonl
    # 3. anywhere: final reward = verifier + WC_WEIGHT * white circle; groups with no spread are dropped
    python competition/citeqa/grpo_data.py merge --rows rows.jsonl --scored wc.jsonl --out grpo.jsonl

Verifier reward in [0, 1]: an unanswerable item earns 1 for the exact refusal; an answerable one earns
0.5 x the share of valid citations + 0.2 x claim coverage + 0.3 x gold-answer recall (capped at the eval's bar),
and 0 when it refuses.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import answer_text, build_messages, check_response, gold_recall  # noqa: E402
from evaluate import GOLD_RECALL_BAR  # noqa: E402

WC_WEIGHT = 0.5
MIN_SPREAD = 0.05


def verifier_reward(item: dict, response: str) -> float:
    c = check_response(response, item["sections"])
    if not item["answerable"]:
        return float(c["refusal"])
    if c["refusal"] or c["n_citations"] == 0:
        return 0.0
    recall = min(1.0, gold_recall(answer_text(response), item["gold_answer"]) / GOLD_RECALL_BAR)
    return 0.5 * c["n_valid"] / c["n_citations"] + 0.2 * c["claim_coverage"] + 0.3 * recall


def cmd_sample(args) -> None:
    from generation import Sampling, build_backend  # noqa: PLC0415 - imports vLLM/torch; merge needs neither

    items = [json.loads(x) for x in Path(args.items).read_text().splitlines() if x.strip()]
    items = items[: args.limit] if args.limit else items
    backend = build_backend(args.backend, args.model, args.revision, args.adapter)
    convs = [{"messages": build_messages(it["sections"], it["question"])} for it in items]
    gens = backend.generate(
        convs,
        Sampling(
            temperature=1.0,
            top_p=1.0,
            top_k=-1 if args.backend == "vllm" else 0,
            max_tokens=args.max_tokens,
            seed=args.seed,
            n=args.k,
        ),
    )
    with Path(args.out).open("w") as f:
        for it, conv, group in zip(items, convs, gens, strict=False):
            texts = [t for t, n in group if n < args.max_tokens]  # a cut completion has no stop token to learn
            if len(set(texts)) < 2:
                continue
            f.write(
                json.dumps(
                    {
                        "id": it["id"],
                        "prompt": conv["messages"],
                        "completions": [[{"role": "assistant", "content": t}] for t in texts],
                        "verifier_rewards": [verifier_reward(it, t) for t in texts],
                        "answer": it["gold_answer"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def cmd_merge(args) -> None:
    rows = {}
    for x in Path(args.rows).read_text().splitlines():
        r = json.loads(x)
        rows[r["id"]] = r
    by_prompt = {json.dumps(r["prompt"]): r for r in rows.values()}
    kept = dropped_flat = dropped_unmatched = 0
    with Path(args.out).open("w") as f:
        for x in Path(args.scored).read_text().splitlines():
            s = json.loads(x)
            src = rows.get(s.get("id")) or by_prompt.get(json.dumps(s["prompt"]))
            if src is None:
                dropped_unmatched += 1
                continue
            ver = {c[0]["content"]: v for c, v in zip(src["completions"], src["verifier_rewards"], strict=False)}
            comps, rewards, parts = [], [], []
            for c, wc in zip(s["completions"], s["rewards"], strict=False):
                v = ver.get(c[0]["content"])
                if v is None:
                    continue
                comps.append(c)
                rewards.append(v + WC_WEIGHT * wc)
                parts.append({"verifier": v, "whitecircle": wc})
            if len(rewards) < 2 or max(rewards) - min(rewards) < MIN_SPREAD:
                dropped_flat += 1  # a group whose replies score alike has advantage ~0 and trains nothing
                continue
            f.write(
                json.dumps(
                    {
                        "id": src["id"],
                        "prompt": s["prompt"],
                        "completions": comps,
                        "rewards": rewards,
                        "reward_parts": json.dumps(parts),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            kept += 1
    print(json.dumps({"kept": kept, "dropped_flat": dropped_flat, "dropped_unmatched": dropped_unmatched}))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--model", required=True)
    s.add_argument("--revision")
    s.add_argument("--adapter")
    s.add_argument("--backend", default="vllm", choices=["vllm", "hf", "server"])
    s.add_argument("--items", required=True)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--k", type=int, default=8)
    s.add_argument("--max-tokens", type=int, default=640)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--out", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--rows", required=True)
    m.add_argument("--scored", required=True)
    m.add_argument("--out", required=True)
    args = ap.parse_args()
    {"sample": cmd_sample, "merge": cmd_merge}[args.cmd](args)


if __name__ == "__main__":
    main()
