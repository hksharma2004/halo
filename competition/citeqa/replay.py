"""Replay rows: general prompts (chat, instruction following, math, tool calls) answered by the base model itself.

Mixed into SFT so training on cited document QA keeps the base behaviour everywhere else (self-distillation: the
answers are Qwen's own, so no outside model's terms apply). Runs in Halo's vLLM image (or --backend hf).

    python competition/citeqa/replay.py --out /mnt/halo/citeqa/replay.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from generation import Sampling, build_backend  # noqa: E402

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
BASE_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
SOURCES = {
    # name: (repo, revision, license, default count)
    "ultrachat": ("HuggingFaceH4/ultrachat_200k", "8049631c405ae6576f93f445c6b8166f76f5505a", "MIT", 120),
    "tulu-if": (
        "allenai/tulu-3-sft-personas-instruction-following",
        "fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e",
        "ODC-BY-1.0",
        90,
    ),
    "gsm8k-train": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "MIT", 50),
    "hermes-tools": (
        "NousResearch/hermes-function-calling-v1",
        "dae3e1d28cfbcf4b915c04ea1e072030529b4bda",
        "Apache-2.0",
        80,
    ),
}
TOOLS_RE = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.S)


def load_prompts(name: str, n: int, rng: random.Random) -> list[dict]:
    from datasets import load_dataset  # noqa: PLC0415 - in both Halo images
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    repo, rev, _, _ = SOURCES[name]
    out = []
    if name == "ultrachat":
        rows = (
            load_dataset(repo, split="train_sft", revision=rev)
            .shuffle(seed=rng.randrange(1 << 30))
            .select(range(n * 2))
        )
        out = [{"messages": [{"role": "user", "content": r["prompt"]}], "ref": r["prompt_id"]} for r in rows]
    elif name == "tulu-if":
        rows = (
            load_dataset(repo, split="train", revision=rev).shuffle(seed=rng.randrange(1 << 30)).select(range(n * 2))
        )
        out = [{"messages": [{"role": "user", "content": r["prompt"]}], "ref": r["id"]} for r in rows]
    elif name == "gsm8k-train":
        rows = (
            load_dataset(repo, "main", split="train", revision=rev)
            .shuffle(seed=rng.randrange(1 << 30))
            .select(range(n * 2))
        )
        out = [{"messages": [{"role": "user", "content": r["question"]}], "ref": r["question"][:60]} for r in rows]
    elif name == "hermes-tools":
        path = hf_hub_download(repo, "func-calling-singleturn.json", repo_type="dataset", revision=rev)
        rows = json.loads(Path(path).read_text())
        rng.shuffle(rows)
        for r in rows:
            conv = r["conversations"]
            sys_msg = next((c["value"] for c in conv if c["from"] == "system"), "")
            user = next((c["value"] for c in conv if c["from"] == "human"), None)
            m = TOOLS_RE.search(sys_msg)
            if not (m and user):
                continue
            try:
                tools = json.loads(m.group(1))
            except ValueError:
                continue
            out.append({"messages": [{"role": "user", "content": user}], "tools": tools, "ref": r["id"]})
            if len(out) >= n * 2:
                break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every source's count")
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    backend = build_backend(args.backend, BASE_MODEL, BASE_REVISION, None)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for name, (repo, rev, lic, count) in SOURCES.items():
            n = max(1, int(count * args.scale))
            prompts = load_prompts(name, n, rng)
            gens = backend.generate(prompts, Sampling(max_tokens=args.max_tokens, seed=args.seed))
            kept = 0
            for p, g in zip(prompts, gens, strict=False):
                text, n_tok = g[0]
                if n_tok >= args.max_tokens or not text.strip():
                    continue  # cut off or empty: would teach the model to stop mid-answer
                if p.get("tools") and "<tool_call>" not in text:
                    continue  # tool rows exist to keep tool calling; a plain-text reply teaches nothing here
                row = {
                    "kind": f"replay-{name}",
                    "prompt": p["messages"] + [{"role": "assistant", "content": text.strip()}],
                    "tools": json.dumps(p.get("tools") or []),
                    "source": f"{repo}@{rev}",
                    "source_ref": str(p["ref"]),
                    "license": lic,
                    "generator": f"self: {BASE_MODEL}@{BASE_REVISION}",
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                kept += 1
                if kept >= n:
                    break
            print(f"{name}: kept {kept}/{n}", file=sys.stderr)


if __name__ == "__main__":
    main()
