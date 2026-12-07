"""General-ability regression check: IFEval (subset), MMLU-Pro, GSM8K and BFCL simple tool calls, on fixed public
subsets pinned to dataset revisions. Run it on the base model and the trained one; --baseline fails the run when
any task drops by more than --max-drop points.

    python competition/citeqa/general.py --model Qwen/Qwen3-4B-Instruct-2507 --backend vllm --out /tmp/general-base
    python competition/citeqa/general.py --model ... --adapter ... --out /tmp/general-ft \
        --baseline /tmp/general-base/metrics.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import load_hub_rows, read_jsonl  # noqa: E402
from generation import Sampling, build_backend  # noqa: E402
from ifeval_checks import follows_all, is_supported  # noqa: E402

REVISIONS = {
    "google/IFEval": "966cd89545d6b6acfd7638bc708b98261ca58e84",
    "TIGER-Lab/MMLU-Pro": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
    "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "gorilla-llm/Berkeley-Function-Calling-Leaderboard": "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
}
SIZES = {"ifeval": 300, "mmlu_pro": 400, "gsm8k": 300, "bfcl": 200}
LETTERS = "ABCDEFGHIJ"


def _sample(rows: list, n: int, seed: int = 1234) -> list:
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    return rows[:n]


# ---------------------------------------------------------------------------------------------------------
# Tasks: each returns (conversations, grader) where grader(response, index) -> bool
# ---------------------------------------------------------------------------------------------------------


def task_ifeval(n: int):
    rows = [
        r
        for r in load_hub_rows("google/IFEval", "train", REVISIONS["google/IFEval"])
        if is_supported(r["instruction_id_list"])
    ]
    rows = _sample(rows, n)
    convs = [{"messages": [{"role": "user", "content": r["prompt"]}]} for r in rows]
    return convs, lambda resp, i: follows_all(resp, rows[i]["instruction_id_list"], rows[i]["kwargs"])


def task_mmlu_pro(n: int):
    rows = _sample(load_hub_rows("TIGER-Lab/MMLU-Pro", "test", REVISIONS["TIGER-Lab/MMLU-Pro"]), n)
    convs = []
    for r in rows:
        opts = "\n".join(f"({LETTERS[j]}) {o}" for j, o in enumerate(r["options"]))
        q = (
            f"Answer the following multiple-choice question about {r['category']}. Think step by step, then end "
            f'with "The answer is (X)" where X is the letter.\n\nQuestion: {r["question"]}\nOptions:\n{opts}'
        )
        convs.append({"messages": [{"role": "user", "content": q}]})

    def grade(resp: str, i: int) -> bool:
        m = re.findall(r"answer is \(?([A-J])\)?", resp)
        return bool(m) and m[-1] == rows[i]["answer"]

    return convs, grade


def task_gsm8k(n: int):
    rows = _sample(load_hub_rows("openai/gsm8k", "test", REVISIONS["openai/gsm8k"], config="main"), n)
    convs = [
        {
            "messages": [
                {
                    "role": "user",
                    "content": r["question"] + "\n\nSolve step by step, then end with "
                    '"The answer is N" where N is a number.',
                }
            ]
        }
        for r in rows
    ]

    def num(s: str) -> float | None:
        try:
            return float(s.replace(",", "").rstrip("."))
        except ValueError:
            return None

    def grade(resp: str, i: int) -> bool:
        gold = num(rows[i]["answer"].split("####")[-1].strip())
        m = re.findall(r"answer is \$?(-?[\d,]*\.?\d+)", resp) or re.findall(r"(-?[\d,]*\.?\d+)", resp)
        return bool(m) and gold is not None and num(m[-1]) == gold

    return convs, grade


def _to_json_schema(p):
    """BFCL's Python-flavoured types as JSON Schema. `properties` maps names to schemas: a parameter may be
    called `type`, so that map is never read as a schema itself."""
    if isinstance(p, list):
        return [_to_json_schema(x) for x in p]
    if not isinstance(p, dict):
        return p
    out = {
        k: {name: _to_json_schema(s) for name, s in v.items()} if k == "properties" else _to_json_schema(v)
        for k, v in p.items()
    }
    if isinstance(out.get("type"), str):
        out["type"] = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}.get(
            out["type"], out["type"]
        )
    return out


def _same(value, allowed: list) -> bool:
    for a in allowed:
        if isinstance(a, str) and isinstance(value, str) and a.strip().lower() == value.strip().lower():
            return True
        if (
            isinstance(a, (int, float))
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and abs(float(a) - float(value)) < 1e-6
        ):
            return True
        if a == value:
            return True
    return False


TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def grade_tool_call(resp: str, ground_truth: list[dict]) -> bool:
    calls = []
    for blob in TOOL_CALL_RE.findall(resp):
        try:
            calls.append(json.loads(blob))
        except ValueError:
            return False
    if len(calls) != 1 or len(ground_truth) != 1:
        return False
    (fname, params), call = next(iter(ground_truth[0].items())), calls[0]
    args = call.get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return False
    if call.get("name") != fname or not isinstance(args, dict) or set(args) - set(params):
        return False
    for p, allowed in params.items():
        if p in args:
            if not _same(args[p], allowed):
                return False
        elif "" not in allowed:
            return False
    return True


def task_bfcl(n: int):
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    repo, rev = (
        "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        REVISIONS["gorilla-llm/Berkeley-Function-Calling-Leaderboard"],
    )

    def read(name: str) -> list[dict]:
        path = hf_hub_download(repo, name, repo_type="dataset", revision=rev)
        return read_jsonl(path)

    answers = {r["id"]: r["ground_truth"] for r in read("possible_answer/BFCL_v3_simple.json")}
    rows = _sample([r for r in read("BFCL_v3_simple.json") if r["id"] in answers], n)
    convs = [
        {
            "messages": r["question"][0],
            "tools": [{"type": "function", "function": _to_json_schema(f)} for f in r["function"]],
        }
        for r in rows
    ]
    return convs, lambda resp, i: grade_tool_call(resp, answers[rows[i]["id"]])


TASKS = {
    "ifeval": (task_ifeval, 1024),
    "mmlu_pro": (task_mmlu_pro, 1024),
    "gsm8k": (task_gsm8k, 1024),
    "bfcl": (task_bfcl, 256),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision")
    ap.add_argument("--adapter")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf", "server"])
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every subset size (0.1 for a smoke run)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline", help="metrics.json of the base model; exit 1 when a task drops past --max-drop")
    ap.add_argument("--max-drop", type=float, default=2.0, help="points (accuracy x 100)")
    args = ap.parse_args()

    backend = build_backend(args.backend, args.model, args.revision, args.adapter)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = {"model": args.model, "adapter": args.adapter, "seeds": args.seeds, "tasks": {}}
    for name in args.tasks:
        build, max_tokens = TASKS[name]
        convs, grade = build(max(1, int(SIZES[name] * args.scale)))
        accs = []
        for seed in args.seeds:
            gens = backend.generate(convs, Sampling(max_tokens=max_tokens, seed=seed))
            hits = [grade(g[0][0], i) for i, g in enumerate(gens)]
            accs.append(100 * sum(hits) / len(hits))
            with (out / f"{name}-seed{seed}.jsonl").open("w") as f:
                for g, h in zip(gens, hits, strict=False):
                    f.write(json.dumps({"response": g[0][0], "correct": h}, ensure_ascii=False) + "\n")
        result["tasks"][name] = {
            "n": len(convs),
            "per_seed": accs,
            "mean": statistics.fmean(accs),
            "std": statistics.pstdev(accs),
        }
        print(f"{name}: {result['tasks'][name]['mean']:.2f} ± {result['tasks'][name]['std']:.2f}", file=sys.stderr)

    failed = []
    if args.baseline:
        base = json.loads(Path(args.baseline).read_text())["tasks"]
        result["deltas"] = {}
        for name, r in result["tasks"].items():
            if name in base:
                d = r["mean"] - base[name]["mean"]
                result["deltas"][name] = d
                if d < -args.max_drop:
                    failed.append(f"{name} {d:+.2f}")
    (out / "metrics.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: round(v["mean"], 2) for k, v in result["tasks"].items()}))
    if failed:
        sys.exit(f"general-ability regression past {args.max_drop} points: {', '.join(failed)}")


if __name__ == "__main__":
    main()
