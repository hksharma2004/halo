"""Modal jobs for the cited document-QA project, on Halo's public 1.3.0 images (the base commit's release).

    modal run competition/citeqa/modal_app.py::smoke                        # no GPU: caches images, lists packages
    modal run competition/citeqa/modal_app.py::replay --scale 1.0
    modal run competition/citeqa/modal_app.py::evaluate --model Qwen/Qwen3-4B-Instruct-2507 --tag base
    modal run competition/citeqa/modal_app.py::train_sft --hf-user <user> [--smoke]
    modal run competition/citeqa/modal_app.py::grpo_sample --hf-user <user>
    modal run competition/citeqa/modal_app.py::train_grpo --hf-user <user>

Secrets: `huggingface-secret` (HF_TOKEN, write) and, for White Circle scoring, `whitecircle-secret`
(WHITECIRCLE_API_KEY). Outputs land on the `citeqa` Volume under /mnt/halo.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import modal

HALO_VERSION = "1.3.0"
GPU = os.environ.get("CITEQA_GPU", "H100")
HERE = Path(__file__).parent
ENV = {
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HALO_IN_CONTAINER": "1",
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
    .env(ENV)
    .add_local_dir(HERE, "/citeqa", ignore=["data", "__pycache__"])
)
volume = modal.Volume.from_name("citeqa", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")
app = modal.App("citeqa")


def _prepare() -> None:
    for d in ("hf/datasets", "tmp", "checkpoints", "citeqa", "evals"):
        Path("/mnt/halo", d).mkdir(parents=True, exist_ok=True)


def _run(cmd: list[str], cwd: str = "/") -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=cwd)


def _config(name: str, hf_user: str) -> str:
    """Copy a recipe from configs/ with HF_USER filled in; returns its path."""
    text = Path("/citeqa/configs", name).read_text().replace("HF_USER", hf_user)
    path = Path("/mnt/halo/tmp", name)
    path.write_text(text)
    return str(path)


def _push(folder: str, repo: str) -> None:
    from huggingface_hub import HfApi  # noqa: PLC0415 - in both images

    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True)
    api.upload_folder(folder_path=folder, repo_id=repo, ignore_patterns=["checkpoint-*", "*.pt", "optimizer*"])


# ---------------------------------------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------------------------------------

PROBE = (
    "import importlib, sys; print(sys.version.split()[0]); "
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


# ---------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------


@app.function(image=vllm_image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3 * 3600)
def replay_job(scale: float) -> None:
    _prepare()
    _run(["python3", "/citeqa/replay.py", "--scale", str(scale), "--out", "/mnt/halo/citeqa/replay.jsonl"])
    volume.commit()


@app.local_entrypoint()
def replay(scale: float = 1.0) -> None:
    replay_job.remote(scale)


# ---------------------------------------------------------------------------------------------------------
# Evals
# ---------------------------------------------------------------------------------------------------------


@app.function(image=vllm_image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=4 * 3600)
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
    model: str = "Qwen/Qwen3-4B-Instruct-2507",
    revision: str = "cdbee75f17c01a7cc42f958dc650907174af0554",
    adapter: str = "",
    data: str = "",
    tag: str = "base",
    general: bool = True,
    scale: float = 1.0,
    limit: int = 0,
    baseline_tag: str = "",
) -> None:
    print(
        json.dumps(eval_job.remote(model, revision, adapter, data, tag, general, scale, limit, baseline_tag), indent=1)
    )


# ---------------------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------------------


@app.function(image=train_image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=8 * 3600)
def sft_job(hf_user: str, smoke: bool) -> None:
    _prepare()
    cfg = _config("sft-lora.yaml", hf_user)
    out = "/mnt/halo/checkpoints/citeqa-sft-lora" + ("-smoke" if smoke else "")
    extra = ["--max_steps=10", "--save_strategy=no", "--eval_strategy=no"] if smoke else []
    _run(["python", "scripts/training/sft.py", cfg, f"--output_dir={out}", *extra], cwd="/workspace")
    if not smoke:
        merged = "/mnt/halo/checkpoints/citeqa-sft-merged"
        _run(
            ["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", out, "--output_dir", merged],
            cwd="/workspace",
        )
        _push(out, f"{hf_user}/citeqa-qwen3-4b-sft-lora")
        _push(merged, f"{hf_user}/citeqa-qwen3-4b-sft")
    volume.commit()


@app.local_entrypoint()
def train_sft(hf_user: str, smoke: bool = False) -> None:
    sft_job.remote(hf_user, smoke)


@app.function(image=vllm_image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3 * 3600)
def grpo_sample_job(hf_user: str, items: str, limit: int, k: int) -> None:
    _prepare()
    _run(
        [
            "python3",
            "/citeqa/grpo_data.py",
            "sample",
            "--model",
            f"{hf_user}/citeqa-qwen3-4b-sft",
            "--items",
            items,
            "--limit",
            str(limit),
            "--k",
            str(k),
            "--out",
            "/mnt/halo/citeqa/grpo-rows.jsonl",
        ]
    )
    volume.commit()


@app.function(
    image=train_image,
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret, modal.Secret.from_name("whitecircle-secret")],
    timeout=6 * 3600,
)
def grpo_score_job(hf_user: str) -> None:
    """No GPU: White Circle scoring, merge with the verifier rewards, push the GRPO dataset."""
    from datasets import Dataset  # noqa: PLC0415

    cfg = (
        Path("/citeqa/configs/whitecircle-score.yaml")
        .read_text()
        .replace("WHITECIRCLE_ENVIRONMENT_ID", os.environ["WHITECIRCLE_ENVIRONMENT_ID"])
    )
    Path("/mnt/halo/tmp/whitecircle-score.yaml").write_text(cfg)
    _run(
        [
            "halo",
            "run",
            "score-offline-grpo",
            "/mnt/halo/tmp/whitecircle-score.yaml",
            "--input",
            "/mnt/halo/citeqa/grpo-rows.jsonl",
            "--output",
            "/mnt/halo/citeqa/grpo-wc.jsonl",
        ],
        cwd="/workspace",
    )
    _run(
        [
            "python",
            "/citeqa/grpo_data.py",
            "merge",
            "--rows",
            "/mnt/halo/citeqa/grpo-rows.jsonl",
            "--scored",
            "/mnt/halo/citeqa/grpo-wc.jsonl",
            "--out",
            "/mnt/halo/citeqa/grpo.jsonl",
        ]
    )
    rows = [json.loads(x) for x in Path("/mnt/halo/citeqa/grpo.jsonl").read_text().splitlines()]
    Dataset.from_list(rows).push_to_hub(f"{hf_user}/citeqa-grpo", private=True)
    volume.commit()


@app.local_entrypoint()
def grpo_data(hf_user: str, items: str = "/mnt/halo/citeqa/train_items.jsonl", limit: int = 600, k: int = 8) -> None:
    grpo_sample_job.remote(hf_user, items, limit, k)
    grpo_score_job.remote(hf_user)


@app.function(image=train_image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=8 * 3600)
def grpo_job(hf_user: str, smoke: bool) -> None:
    _prepare()
    cfg = _config("offline-grpo-lora.yaml", hf_user)
    out = "/mnt/halo/checkpoints/citeqa-grpo-lora" + ("-smoke" if smoke else "")
    extra = ["--max_steps=10", "--save_strategy=no"] if smoke else []
    _run(["python", "scripts/training/grpo/offline.py", cfg, f"--output_dir={out}", *extra], cwd="/workspace")
    if not smoke:
        _push(out, f"{hf_user}/citeqa-qwen3-4b-grpo-lora")
    volume.commit()


@app.local_entrypoint()
def train_grpo(hf_user: str, smoke: bool = False) -> None:
    grpo_job.remote(hf_user, smoke)
