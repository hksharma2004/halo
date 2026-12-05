"""Batched sampling with three backends: vLLM in process (Halo's vLLM image), transformers (Halo's training image),
or a running vLLM server's OpenAI-compatible API (`VLLM_SERVER_URL`).

Each renders prompts with the model's own chat template (the server applies it itself) and returns the text and the
number of generated tokens, so every caller (eval, replay, GRPO sampling) sees the same prompts whichever backend runs.
"""

from __future__ import annotations

import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass


@dataclass
class Sampling:
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    max_tokens: int = 512
    seed: int = 0
    n: int = 1


def render(tokenizer, conversations: list[dict]) -> list[str]:
    """conversations: [{"messages": [...], "tools": [...] or None}] -> prompt strings ending in the generation prompt."""
    out = []
    for c in conversations:
        kw = {"tools": c["tools"]} if c.get("tools") else {}
        out.append(tokenizer.apply_chat_template(c["messages"], tokenize=False, add_generation_prompt=True, **kw))
    return out


class VLLMBackend:
    def __init__(self, model: str, revision: str | None = None, adapter: str | None = None, max_model_len: int = 8192):
        from vllm import LLM  # noqa: PLC0415 - present only in the vLLM image
        from vllm.lora.request import LoRARequest  # noqa: PLC0415

        self.llm = LLM(
            model=model,
            revision=revision,
            max_model_len=max_model_len,
            enable_lora=bool(adapter),
            max_lora_rank=64,
            gpu_memory_utilization=0.88,
            seed=0,
        )
        self.tokenizer = self.llm.get_tokenizer()
        self.lora = LoRARequest("adapter", 1, adapter) if adapter else None

    def generate(self, conversations: list[dict], s: Sampling) -> list[list[tuple[str, int]]]:
        from vllm import SamplingParams  # noqa: PLC0415

        sp = SamplingParams(
            temperature=s.temperature, top_p=s.top_p, top_k=s.top_k, max_tokens=s.max_tokens, seed=s.seed, n=s.n
        )
        outs = self.llm.generate(render(self.tokenizer, conversations), sp, lora_request=self.lora)
        return [[(o.text, len(o.token_ids)) for o in r.outputs] for r in outs]


class HFBackend:
    def __init__(self, model: str, revision: str | None = None, adapter: str | None = None, batch_size: int = 16):
        import torch  # noqa: PLC0415 - present only in the training image
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            model, revision=revision, dtype=torch.bfloat16, device_map="cuda"
        )
        if adapter:
            from peft import PeftModel  # noqa: PLC0415

            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload()
        self.model.eval()
        self.batch_size = batch_size

    def generate(self, conversations: list[dict], s: Sampling) -> list[list[tuple[str, int]]]:
        torch, tok = self.torch, self.tokenizer
        prompts = render(tok, conversations)
        results: list[list[tuple[str, int]]] = []
        torch.manual_seed(s.seed)
        for i in range(0, len(prompts), self.batch_size):
            batch = tok(prompts[i : i + self.batch_size], return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                gen = self.model.generate(
                    **batch,
                    do_sample=s.temperature > 0,
                    temperature=s.temperature or None,
                    top_p=s.top_p,
                    top_k=s.top_k,
                    max_new_tokens=s.max_tokens,
                    num_return_sequences=s.n,
                    pad_token_id=tok.pad_token_id,
                )
            gen = gen[:, batch["input_ids"].shape[1] :]
            for j in range(0, gen.shape[0], s.n):
                group = []
                for row in gen[j : j + s.n]:
                    ids = [t for t in row.tolist() if t != tok.pad_token_id]
                    group.append((tok.decode(ids, skip_special_tokens=True), len(ids)))
                results.append(group)
        return results


class ServerBackend:
    """A vLLM server started apart from this process. `model` is the served name: the base model's, or the
    `--lora-modules` name of an adapter."""

    def __init__(self, model: str, url: str | None = None, workers: int = 32):
        url = (url or os.environ.get("VLLM_SERVER_URL") or "").rstrip("/")
        if not url:
            raise SystemExit("set VLLM_SERVER_URL (e.g. http://localhost:8000) for --backend server")
        self.url = url if url.endswith("/v1") else f"{url}/v1"
        self.api_key = os.environ.get("VLLM_API_KEY")  # a server started with --api-key, or a hosted endpoint
        self.model = model
        self.workers = workers

    def _one(self, conv: dict, s: Sampling) -> list[tuple[str, int]]:
        body = {
            "model": self.model,
            "messages": conv["messages"],
            "temperature": s.temperature,
            "top_p": s.top_p,
            "top_k": s.top_k,
            "max_tokens": s.max_tokens,
            "seed": s.seed,
            "n": s.n,
        }
        if conv.get("tools"):  # rendered into the prompt; the call comes back as raw <tool_call> text to grade
            body |= {"tools": conv["tools"], "tool_choice": "none"}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(f"{self.url}/chat/completions", data=json.dumps(body).encode(), headers=headers)
        with urllib.request.urlopen(req, timeout=600) as r:
            res = json.load(r)
        # vLLM reports completion tokens for the whole request; split evenly across the n choices
        per_choice = res["usage"]["completion_tokens"] // max(len(res["choices"]), 1)
        return [(c["message"]["content"] or "", per_choice) for c in res["choices"]]

    def generate(self, conversations: list[dict], s: Sampling) -> list[list[tuple[str, int]]]:
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(lambda c: self._one(c, s), conversations))


def build_backend(name: str, model: str, revision: str | None, adapter: str | None, max_model_len: int = 8192):
    if name == "vllm":
        return VLLMBackend(model, revision, adapter, max_model_len)
    if name == "hf":
        return HFBackend(model, revision, adapter)
    if name == "server":
        if revision or adapter:
            raise SystemExit("--backend server serves what the server was launched with: drop --revision/--adapter")
        return ServerBackend(model)
    raise ValueError(f"unknown backend {name!r}: use vllm, hf or server")
