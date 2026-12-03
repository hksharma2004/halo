"""Batched sampling from a local model with two backends: vLLM (Halo's vLLM image) or transformers (Halo's training image).

Both render prompts with the model's own chat template and return the text and the number of generated tokens,
so every caller (eval, replay, GRPO sampling) sees the same prompts whichever backend runs.
"""

from __future__ import annotations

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


def build_backend(name: str, model: str, revision: str | None, adapter: str | None, max_model_len: int = 8192):
    if name == "vllm":
        return VLLMBackend(model, revision, adapter, max_model_len)
    if name == "hf":
        return HFBackend(model, revision, adapter)
    raise ValueError(f"unknown backend {name!r}: use vllm or hf")
