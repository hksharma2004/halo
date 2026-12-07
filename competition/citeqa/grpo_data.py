"""Offline GRPO data: sample completions from the SFT model, score each with the citation verifier, then merge the
White Circle policy score that `halo run score-offline-grpo` writes.

    # 1. in the vLLM image: K completions per prompt, verifier reward attached
    python competition/citeqa/grpo_data.py sample --model <sft model> --items train_items.jsonl --out rows.jsonl
    # 2. in the training image: White Circle score (rewards = the policy term only); a completion the rate limit
    #    turned away is dropped, so `pending` writes what is left and the next pass scores only that
    halo run score-offline-grpo competition/citeqa/configs/whitecircle-score.yaml --input rows.jsonl --output wc.jsonl
    python competition/citeqa/grpo_data.py pending --rows rows.jsonl --scored wc.jsonl --out left.jsonl
    # 3. anywhere: final reward = verifier + --wc-weight x White Circle; groups with no spread are dropped
    python competition/citeqa/grpo_data.py merge --rows rows.jsonl --scored wc.jsonl wc-2.jsonl --wc-weight 0.5 --out grpo.jsonl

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
from common import answer_text, build_messages, check_response, gold_recall, read_jsonl  # noqa: E402
from evaluate import GOLD_RECALL_BAR  # noqa: E402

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

    items = read_jsonl(args.items)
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
            rewards = [verifier_reward(it, t) for t in texts]
            if sum(rewards) / len(rewards) > args.max_mean or max(rewards) - min(rewards) < args.min_spread:
                continue  # a prompt the model already solves, or one its replies all score alike on, teaches little
            f.write(
                json.dumps(
                    {
                        "id": it["id"],
                        "prompt": conv["messages"],
                        "completions": [[{"role": "assistant", "content": t}] for t in texts],
                        "verifier_rewards": rewards,
                        "answer": it["gold_answer"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def _scored_groups(paths: list[str]) -> list[dict]:
    """White Circle output rows of every pass, one group per prompt: a completion resent in a later pass joins
    the group the earlier pass started."""
    groups: dict[str, dict] = {}
    for path in paths:
        for s in read_jsonl(path):
            key = s.get("id") or json.dumps(s["prompt"])
            g = groups.setdefault(key, {"id": s.get("id"), "prompt": s["prompt"], "completions": [], "rewards": []})
            g["completions"] += s["completions"]
            g["rewards"] += s["rewards"]
    return list(groups.values())


def cmd_pending(args) -> None:
    """Rows holding only the completions no pass has scored yet, for the next White Circle pass."""
    done = {
        (g["id"] or json.dumps(g["prompt"]), c[0]["content"])
        for g in _scored_groups(args.scored)
        for c in g["completions"]
    }
    left = 0
    with Path(args.out).open("w") as f:
        for r in read_jsonl(args.rows):
            key = r["id"] or json.dumps(r["prompt"])
            keep = [i for i, c in enumerate(r["completions"]) if (key, c[0]["content"]) not in done]
            if not keep:
                continue
            row = {**r, "completions": [r["completions"][i] for i in keep]}
            row["verifier_rewards"] = [r["verifier_rewards"][i] for i in keep]
            f.write(json.dumps(row) + "\n")
            left += len(keep)
    print(json.dumps({"unscored_completions": left}))


def cmd_merge(args) -> None:
    rows = {r["id"]: r for r in read_jsonl(args.rows)}
    by_prompt = {json.dumps(r["prompt"]): r for r in rows.values()}
    kept = dropped_flat = dropped_unmatched = 0
    with Path(args.out).open("w") as f:
        for s in _scored_groups(args.scored):
            src = rows.get(s["id"]) or by_prompt.get(json.dumps(s["prompt"]))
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
                rewards.append(v + args.wc_weight * wc)
                parts.append({"verifier": v, "whitecircle": wc})
            if len(rewards) < 2 or max(rewards) - min(rewards) < args.min_spread:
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
    s.add_argument("--max-mean", type=float, default=1.0, help="drop prompts whose mean verifier reward is above this")
    s.add_argument("--min-spread", type=float, default=0.0, help="drop prompts whose rewards span less than this")
    s.add_argument("--out", required=True)
    pend = sub.add_parser("pending")
    pend.add_argument("--rows", required=True)
    pend.add_argument("--scored", nargs="+", required=True, help="score-offline-grpo output of every pass so far")
    pend.add_argument("--out", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--rows", required=True)
    m.add_argument("--scored", nargs="+", required=True, help="score-offline-grpo output of every pass")
    m.add_argument("--wc-weight", type=float, default=0.5, help="0 keeps the verifier reward alone")
    m.add_argument("--min-spread", type=float, default=MIN_SPREAD, help="drop groups whose rewards span less")
    m.add_argument("--out", required=True)
    args = ap.parse_args()
    {"sample": cmd_sample, "pending": cmd_pending, "merge": cmd_merge}[args.cmd](args)


if __name__ == "__main__":
    main()
