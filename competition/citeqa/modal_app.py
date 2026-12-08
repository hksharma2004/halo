"""Modal jobs for the cited document-QA project, on Halo's public 1.3.0 images (the base commit's release).

    modal run competition/citeqa/modal_app.py::smoke                        # no GPU: caches images, lists packages
    CITEQA_WHITECIRCLE=1 modal run competition/citeqa/modal_app.py::wc_policies [--no-dry-run]
    modal volume put citeqa data/citeqa/release /citeqa/release && \
        CITEQA_GPU= modal run competition/citeqa/modal_app.py::publish --hf-user <user>
    modal run competition/citeqa/modal_app.py::replay --scale 1.0
    modal run competition/citeqa/modal_app.py::evaluate --data <user>/citeqa-eval@test --tag base
    modal run competition/citeqa/modal_app.py::train_sft --hf-user <user> [--smoke]
    CITEQA_WHITECIRCLE=1 modal run competition/citeqa/modal_app.py::grpo_data --hf-user <user>    # arms verifier, wc
    modal run competition/citeqa/modal_app.py::train_grpo --hf-user <user> --arm wc [--smoke]

Secrets: `huggingface-secret` (HF_TOKEN, write) and, for White Circle scoring, `custom-secret`
(WHITECIRCLE_API_KEY), named only when CITEQA_WHITECIRCLE=1 is set at launch.
Outputs land on the `citeqa` Volume under /mnt/halo.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import modal

HALO_VERSION = "1.3.0"
GPU = os.environ.get("CITEQA_GPU", "H100") or None  # empty: CPU only, for the no-GPU jobs
# Every GPU function carries a hard timeout sized to its job: a hung run is killed, never left billing.
HERE = Path(__file__).parent
ENV = {
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HALO_IN_CONTAINER": "1",
    "CITEQA_HUB_CACHE": "/mnt/halo/hub-rows",
}

train_image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:hopper-{HALO_VERSION}")
    .entrypoint([])
    .env(ENV)
    .add_local_dir(HERE, "/citeqa", ignore=["data", "__pycache__"])
)
vllm_image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO_VERSION}")
    .entrypoint([])
    .run_commands(
        'ln -sf "$(command -v python3)" /usr/local/bin/python',  # Modal looks for `python`
        # Modal's container client needs these and the vLLM image lacks them; pure Python, nothing else imports them.
        "uv pip install --system --no-cache --no-deps grpclib==0.4.9 h2==4.4.1 hpack==4.2.0 hyperframe==6.1.0",
    )
    .env(ENV)
    .add_local_dir(HERE, "/citeqa", ignore=["data", "__pycache__"])
)
volume = modal.Volume.from_name("citeqa", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")
# Modal resolves every secret an app names at launch, so the White Circle one is named only when asked for. The
# container must see the same functions: there the secret's own WHITECIRCLE_API_KEY stands for the launch flag.
wc_secrets = (
    [modal.Secret.from_name("custom-secret")]
    if os.environ.get("CITEQA_WHITECIRCLE") or os.environ.get("WHITECIRCLE_API_KEY")
    else []
)
app = modal.App("citeqa")


def _prepare() -> None:
    for d in ("hf/datasets", "tmp", "checkpoints", "citeqa", "evals"):
        Path("/mnt/halo", d).mkdir(parents=True, exist_ok=True)


def _run(cmd: list[str], cwd: str = "/") -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=cwd)


def _config(name: str, **fill: str) -> str:
    """Copy a recipe from configs/ with its upper-case placeholders filled in; returns its path."""
    text = Path("/citeqa/configs", name).read_text()
    for key, value in fill.items():
        text = text.replace(key, value)
    path = Path("/mnt/halo/tmp", name)
    path.write_text(text)
    return str(path)


def _push(folder: str, repo: str) -> None:
    from huggingface_hub import HfApi  # noqa: PLC0415 - in both images

    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True)
    api.upload_folder(folder_path=folder, repo_id=repo, ignore_patterns=["checkpoint-*", "*.pt", "optimizer*"])


def _final_adapter(out: str) -> str:
    """The adapter a run ended with: Halo writes it to the last checkpoint-<step>/, not to the output dir."""
    if Path(out, "adapter_config.json").exists():
        return out
    steps = [d for d in Path(out).glob("checkpoint-*") if (d / "adapter_config.json").exists()]
    if not steps:
        raise FileNotFoundError(f"no adapter_config.json in {out} or any checkpoint-* under it")
    return str(max(steps, key=lambda d: int(d.name.split("-")[1])))


def _finish(out: str, name: str, hf_user: str) -> None:
    """Merge a run's final adapter into its base and push both, privately, as <name>-lora and <name>."""
    adapter, merged = _final_adapter(out), f"/mnt/halo/checkpoints/{name}"
    _run(
        ["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", adapter, "--output_dir", merged],
        cwd="/workspace",
    )
    _push(adapter, f"{hf_user}/{name}-lora")
    _push(merged, f"{hf_user}/{name}")


# ---------------------------------------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------------------------------------

PROBE = (
    "import importlib, importlib.util, sys; print(sys.version.split()[0]); "
    "[print(m, getattr(importlib.import_module(m), '__version__', 'ok')) if importlib.util.find_spec(m) "
    "else print(m, 'MISSING') for m in ('torch','transformers','peft','datasets','huggingface_hub','pandas',"
    "'pyarrow','vllm','halo','whitecircle')]"
)


@app.function(image=train_image, timeout=1800)
def probe_train_image() -> None:
    _run(["python", "-c", PROBE])


@app.function(image=vllm_image, timeout=1800)
def probe_vllm_image() -> None:
    _run(["python3", "-c", PROBE])


@app.local_entrypoint()
def smoke() -> None:
    """No GPU: pulls and caches both images and reports which packages each one holds."""
    probe_train_image.remote()
    probe_vllm_image.remote()


WC_ENVIRONMENT = "24f6232b-7a12-4481-b70c-cd675149f287"


@app.function(image=train_image, secrets=wc_secrets, timeout=600)
def wc_policies_job(dry_run: bool) -> None:
    """No GPU: create the grounding policies in the White Circle environment (or show what a run would change)."""
    _run(
        [
            "halo",
            "run",
            "create-whitecircle-policies",
            "--",
            "--environment-id",
            WC_ENVIRONMENT,
            "--policies",
            "/citeqa/configs/whitecircle-policies.json",
            "--region",
            "us",
        ]
        + (["--dry-run"] if dry_run else []),
        cwd="/workspace",
    )


@app.local_entrypoint()
def wc_policies(dry_run: bool = True) -> None:
    wc_policies_job.remote(dry_run)


# ---------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------


REPLAY_PROMPTS = "/mnt/halo/citeqa/replay-prompts.jsonl"


@app.function(image=train_image, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=1800)
def replay_prompts_job(scale: float) -> None:
    """No GPU: sample the replay prompts, since the vLLM image has no `datasets`."""
    _prepare()
    _run(["python", "/citeqa/replay.py", "prompts", "--prompts", REPLAY_PROMPTS, "--scale", str(scale)])
    volume.commit()


@app.function(image=vllm_image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3600)
def replay_job() -> None:
    _prepare()
    _run(
        [
            "python3",
            "/citeqa/replay.py",
            "generate",
            "--prompts",
            REPLAY_PROMPTS,
            "--out",
            "/mnt/halo/citeqa/replay.jsonl",
        ]
    )
    volume.commit()


@app.local_entrypoint()
def replay(scale: float = 1.0) -> None:
    replay_prompts_job.remote(scale)
    replay_job.remote()


@app.function(image=train_image, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=1800)
def publish_job(hf_user: str) -> None:
    """No GPU: push the release built locally and uploaded to the Volume as private datasets with their cards."""
    _run(["python", "/citeqa/build_datasets.py", "--out", "/mnt/halo/citeqa/release", "--publish", hf_user])


@app.local_entrypoint()
def publish(hf_user: str) -> None:
    publish_job.remote(hf_user)


@app.function(image=train_image, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=1800)
def publish_eval_split_job(hf_user: str, split: str) -> None:
    """No GPU: push one split of citeqa-eval from the release on the Volume, leaving the other splits as they are."""
    _run(
        [
            "python",
            "/citeqa/build_datasets.py",
            "--out",
            "/mnt/halo/citeqa/release",
            "--publish",
            hf_user,
            "--eval-split",
            split,
        ]
    )


@app.local_entrypoint()
def publish_eval_split(hf_user: str, split: str) -> None:
    publish_eval_split_job.remote(hf_user, split)


@app.function(image=train_image, secrets=[hf_secret], timeout=600)
def upload_cards_job(hf_user: str) -> None:
    """No GPU: write each cards/hub/<repo>.md as the README of <hf_user>/<repo>; a citeqa-qwen3-* name is a model."""
    from huggingface_hub import HfApi  # noqa: PLC0415 - in both images

    api = HfApi()
    for card in sorted(Path("/citeqa/cards/hub").glob("*.md")):
        kind = "model" if card.stem.startswith("citeqa-qwen3") else "dataset"
        repo = f"{hf_user}/{card.stem}"
        api.upload_file(
            path_or_fileobj=str(card),
            path_in_repo="README.md",
            repo_id=repo,
            repo_type=kind,
            commit_message="Model card for the White Circle Halo Competition"
            if kind == "model"
            else "Dataset card for the White Circle Halo Competition",
        )
        print(f"{kind} {repo}: card uploaded", flush=True)


@app.local_entrypoint()
def upload_cards(hf_user: str) -> None:
    upload_cards_job.remote(hf_user)


# ---------------------------------------------------------------------------------------------------------
# Evals
# ---------------------------------------------------------------------------------------------------------


@app.function(image=train_image, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=1800)
def fetch_eval_rows_job(data: str, general: bool) -> None:
    """No GPU: refill the Hub-row cache the vLLM image reads, since that image has no `datasets`."""
    _prepare()
    shutil.rmtree(ENV["CITEQA_HUB_CACHE"], ignore_errors=True)
    code = f"from evaluate import load_items; load_items({data!r}, 0)"
    if general:
        code += "; import general; [t(1) for t in (general.task_ifeval, general.task_mmlu_pro, general.task_gsm8k)]"
    _run(["python", "-c", code], cwd="/citeqa")
    volume.commit()


@app.function(image=vllm_image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=90 * 60)
def eval_job(
    model: str,
    revision: str,
    adapter: str,
    data: str,
    tag: str,
    general: bool,
    scale: float,
    limit: int,
    baseline_tag: str,
) -> dict:
    _prepare()
    out = f"/mnt/halo/evals/{tag}"
    common = (
        ["--model", model, "--backend", "vllm"]
        + (["--revision", revision] if revision else [])
        + (["--adapter", adapter] if adapter else [])
    )
    _run(
        ["python3", "/citeqa/evaluate.py", *common, "--data", data, "--out", f"{out}/docqa"]
        + (["--limit", str(limit)] if limit else [])
    )
    if general:
        base = [] if not baseline_tag else ["--baseline", f"/mnt/halo/evals/{baseline_tag}/general/metrics.json"]
        subprocess.run(
            ["python3", "/citeqa/general.py", *common, "--scale", str(scale), "--out", f"{out}/general", *base]
        )  # a regression exits 1; the metrics are still written and returned
    volume.commit()
    res = {"docqa": json.loads(Path(f"{out}/docqa/metrics.json").read_text())["summary"]}
    if general and Path(f"{out}/general/metrics.json").exists():
        res["general"] = json.loads(Path(f"{out}/general/metrics.json").read_text())
    return res


@app.local_entrypoint()
def evaluate(
    data: str,
    model: str = "Qwen/Qwen3-4B-Instruct-2507",
    revision: str = "cdbee75f17c01a7cc42f958dc650907174af0554",
    adapter: str = "",
    tag: str = "base",
    general: bool = True,
    scale: float = 1.0,
    limit: int = 0,
    baseline_tag: str = "",
) -> None:
    if not data.endswith(".jsonl"):
        fetch_eval_rows_job.remote(data, general)
    print(
        json.dumps(eval_job.remote(model, revision, adapter, data, tag, general, scale, limit, baseline_tag), indent=1)
    )


# ---------------------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------------------


@app.function(image=train_image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3 * 3600)
def sft_job(hf_user: str, smoke: bool) -> None:
    _prepare()
    cfg = _config("sft-lora.yaml", HF_USER=hf_user)
    out = "/mnt/halo/checkpoints/citeqa-sft-lora" + ("-smoke" if smoke else "")
    extra = ["--max_steps=10", "--save_strategy=no", "--eval_strategy=no"] if smoke else []
    _run(["python", "scripts/training/sft.py", cfg, f"--output_dir={out}", *extra], cwd="/workspace")
    if not smoke:
        _finish(out, "citeqa-qwen3-4b-sft", hf_user)
    volume.commit()


@app.function(image=train_image, volumes={"/mnt/halo": volume}, secrets=[hf_secret], memory=65536, timeout=3600)
def finish_job(out: str, name: str, hf_user: str) -> None:
    """No GPU: merge and push a finished run again, when only that step failed."""
    _prepare()
    _finish(out, name, hf_user)
    volume.commit()


@app.local_entrypoint()
def finish(out: str, name: str, hf_user: str) -> None:
    finish_job.remote(out, name, hf_user)


@app.local_entrypoint()
def train_sft(hf_user: str, smoke: bool = False) -> None:
    sft_job.remote(hf_user, smoke)


@app.function(image=train_image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=2 * 3600)
def retrain_job() -> None:
    """Run train.sh as a judge would: this folder dropped into the public Halo image, nothing else prepared."""
    _prepare()
    shutil.copytree("/citeqa", "/workspace/competition/citeqa", dirs_exist_ok=True)
    out = "/mnt/halo/retrain"
    shutil.rmtree(out, ignore_errors=True)
    _run(["bash", "-c", f"time bash competition/citeqa/train.sh {out}"], cwd="/workspace")
    volume.commit()


@app.local_entrypoint()
def retrain() -> None:
    retrain_job.remote()


# GRPO arms, by the weight of the White Circle term in the reward: arm C trains on the verifier alone.
ARMS = {"verifier": 0.0, "wc": 0.5}


def _grpo_rows(round_tag: str, kind: str) -> str:
    return f"/mnt/halo/citeqa/grpo-{round_tag}-{kind}.jsonl"


@app.function(image=vllm_image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=90 * 60)
def grpo_sample_job(
    model: str, items: str, limit: int, k: int, round_tag: str, max_mean: float, min_spread: float
) -> None:
    _prepare()
    _run(
        ["python3", "/citeqa/grpo_data.py", "sample", "--model", model, "--items", items]
        + ["--limit", str(limit), "--k", str(k), "--out", _grpo_rows(round_tag, "rows")]
        + ["--max-mean", str(max_mean), "--min-spread", str(min_spread)]
    )
    volume.commit()


def _complete_lines(path: str) -> bool:
    """Whether `path` holds a scored row, after dropping a last line a stopped writer left cut off."""
    file = Path(path)
    if not file.exists():
        return False
    lines = file.read_text().split("\n")
    keep = [line for line in lines[:-1] if line.strip()]
    if lines[-1].strip():
        try:
            json.loads(lines[-1])
            keep.append(lines[-1])
        except json.JSONDecodeError:
            pass
    file.write_text("".join(line + "\n" for line in keep))
    return bool(keep)


@app.function(
    image=train_image,
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret, *wc_secrets],
    timeout=6 * 3600,
)
def grpo_score_job(hf_user: str, round_tag: str, arms: str) -> None:
    """No GPU: White Circle scoring, then one dataset per arm with the verifier rewards merged in.

    Scoring runs under the project's per-second event limit (wc_score.py). Each pass scores what the passes before
    it left, its own earlier runs included, so a stopped job resumes where it stood.
    """
    from datasets import Dataset  # noqa: PLC0415

    rows = _grpo_rows(round_tag, "rows")
    written = [n for n in range(1, 20) if Path(_grpo_rows(round_tag, f"wc-{n}")).exists()]
    passes = [_grpo_rows(round_tag, f"wc-{n}") for n in written if _complete_lines(_grpo_rows(round_tag, f"wc-{n}"))]
    first = max(written, default=0) + 1
    for n in range(first, first + 6):
        pending = _grpo_rows(round_tag, f"left-{n}")
        left = subprocess.run(
            ["python", "/citeqa/grpo_data.py", "pending", "--rows", rows, "--scored", *passes, "--out", pending],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        print(left, flush=True)
        if json.loads(left)["unscored_completions"] == 0:
            break
        scored = _grpo_rows(round_tag, f"wc-{n}")
        _run(
            ["python", "/citeqa/wc_score.py", "/citeqa/configs/whitecircle-score.yaml"]
            + ["--input", pending, "--output", scored],
            cwd="/workspace",
        )
        volume.commit()
        if not _complete_lines(scored):
            raise RuntimeError(f"White Circle pass {n} scored nothing: check the project's rate limit and quota")
        passes.append(scored)
    for arm in arms.split(","):
        merged = _grpo_rows(round_tag, arm)
        _run(
            ["python", "/citeqa/grpo_data.py", "merge", "--rows", rows, "--scored", *passes]
            + ["--wc-weight", str(ARMS[arm]), "--out", merged]
        )
        Dataset.from_json(merged).push_to_hub(f"{hf_user}/citeqa-grpo-{round_tag}-{arm}", private=True)
    volume.commit()


@app.local_entrypoint()
def grpo_data(
    hf_user: str,
    model: str = "",
    round_tag: str = "r1",
    arms: str = "verifier,wc",
    items: str = "/mnt/halo/citeqa/release/citeqa-grpo-pool.jsonl",
    limit: int = 600,
    k: int = 8,
    max_mean: float = 1.0,
    min_spread: float = 0.0,
) -> None:
    """Sample from `model` (the SFT model by default), keep the prompts it has not solved, score, and push one
    dataset per arm."""
    model = model or f"{hf_user}/citeqa-qwen3-4b-sft"
    grpo_sample_job.remote(model, items, limit, k, round_tag, max_mean, min_spread)
    grpo_score_job.remote(hf_user, round_tag, arms)


@app.function(image=train_image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3 * 3600)
def grpo_job(hf_user: str, base_model: str, round_tag: str, arm: str, smoke: bool) -> None:
    _prepare()
    name = f"citeqa-qwen3-4b-grpo-{round_tag}-{arm}"
    cfg = _config("offline-grpo-lora.yaml", MODEL=base_model, DATASET=f"{hf_user}/citeqa-grpo-{round_tag}-{arm}")
    out = f"/mnt/halo/checkpoints/{name}-lora" + ("-smoke" if smoke else "")
    extra = ["--max_steps=10", "--save_strategy=no"] if smoke else []
    _run(["python", "scripts/training/grpo/offline.py", cfg, f"--output_dir={out}", *extra], cwd="/workspace")
    if not smoke:
        _finish(out, name, hf_user)
    volume.commit()


@app.local_entrypoint()
def train_grpo(hf_user: str, arm: str, base_model: str = "", round_tag: str = "r1", smoke: bool = False) -> None:
    """Arm `verifier` (C) or `wc` (D) on top of `base_model`, the SFT model by default."""
    grpo_job.remote(hf_user, base_model or f"{hf_user}/citeqa-qwen3-4b-sft", round_tag, arm, smoke)


@app.function(image=train_image, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=1800)
def join_rounds_job(hf_user: str, rounds: str, round_tag: str, arms: str) -> None:
    """No GPU: one dataset per arm holding the merged groups of every round in `rounds`, under `round_tag`."""
    from datasets import Dataset  # noqa: PLC0415

    for arm in arms.split(","):
        joined = _grpo_rows(round_tag, arm)
        with Path(joined).open("w") as out:
            for source in rounds.split(","):
                out.write(Path(_grpo_rows(source, arm)).read_text())
        groups = Path(joined).read_text().count("\n")
        print(f"{arm}: {groups} groups", flush=True)
        Dataset.from_json(joined).push_to_hub(f"{hf_user}/citeqa-grpo-{round_tag}-{arm}", private=True)
    volume.commit()


@app.local_entrypoint()
def join_rounds(hf_user: str, rounds: str, round_tag: str, arms: str = "verifier,wc") -> None:
    """Train on several rounds' groups at once, e.g. hard answerable groups plus a refusal round."""
    join_rounds_job.remote(hf_user, rounds, round_tag, arms)
