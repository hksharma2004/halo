"""OpenAI-compatible chat calls to the data-labelling providers (Nebius Token Factory, OpenRouter, Baseten Model APIs), and .env loading.

Standard library only. Each provider reads its key, base URL and model from the environment, so a
participant or a judge can point the generator at any OpenAI-compatible endpoint.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

PROVIDERS = {
    # name: (key var, base-url var, default base url, model var, default model, request extras)
    # Reasoning stays off: the tasks are extractive, and hidden reasoning tokens are billed.
    "nebius": (
        "NEBIUS_API_KEY",
        "NEBIUS_BASE_URL",
        "https://api.tokenfactory.nebius.com/v1",
        "NEBIUS_MODEL",
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        {"reasoning_effort": "none"},
    ),
    "openrouter": (
        "OPENROUTER_API_KEY",
        "OPENROUTER_BASE_URL",
        "https://openrouter.ai/api/v1",
        "OPENROUTER_MODEL",
        "qwen/qwen3-235b-a22b-2507",
        {},
    ),
    "baseten": (
        "BASETEN_API_KEY",
        "BASETEN_BASE_URL",
        "https://inference.baseten.co/v1",
        "BASETEN_MODEL",
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        {"reasoning_effort": "none"},
    ),
}

# Tokens billed so far in this process, per provider: {"nebius": Counter(prompt=..., completion=...)}.
usage: dict[str, Counter] = {name: Counter() for name in PROVIDERS}


def load_env(path: str = ".env") -> None:
    """Read KEY=VALUE lines into os.environ without overriding variables already set."""
    env = Path(path)
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        m = re.match(r"^([A-Z_][A-Z0-9_]*)=(.*)$", line.strip())
        if m and m.group(2) and m.group(1) not in os.environ:
            os.environ[m.group(1)] = m.group(2).strip().strip('"')


def model_name(provider: str) -> str:
    _, _, _, model_var, default, _ = PROVIDERS[provider]
    return os.environ.get(model_var, default)


def chat(
    provider: str, messages: list[dict], temperature: float = 0.7, max_tokens: int = 800, retries: int = 5
) -> str:
    """Return the assistant text of one chat completion; raises after `retries` failed attempts."""
    key_var, url_var, default_url, _, _, extras = PROVIDERS[provider]
    key = os.environ.get(key_var)
    if not key:
        raise RuntimeError(f"{key_var} is not set: put it in .env or the environment to use provider {provider!r}")
    base = os.environ.get(url_var, default_url).rstrip("/")
    body = {
        "model": model_name(provider),
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        **extras,
    }
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                reply = json.load(r)
            u = reply.get("usage") or {}
            usage[provider].update(prompt=u.get("prompt_tokens", 0), completion=u.get("completion_tokens", 0))
            choices = reply.get("choices") or []
            if choices:
                return choices[0]["message"].get("content") or ""
            raise RuntimeError("reply carried no choices")
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 404) or attempt == retries - 1:
                raise RuntimeError(f"{provider} HTTP {e.code}: {e.read()[:300]!r}") from e
        except Exception:  # noqa: BLE001
            if attempt == retries - 1:
                raise
        wait = 3 * 2**attempt
        print(f"  {provider} retry in {wait}s", file=sys.stderr)
        time.sleep(wait)
    raise RuntimeError("unreachable")
