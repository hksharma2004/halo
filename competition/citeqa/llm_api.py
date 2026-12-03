"""OpenAI-compatible chat calls to the data-labelling providers (Nebius Token Factory, OpenRouter), and .env loading.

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
from pathlib import Path

PROVIDERS = {
    # name: (key var, base-url var, default base url, model var, default model)
    "nebius": (
        "NEBIUS_API_KEY",
        "NEBIUS_BASE_URL",
        "https://api.tokenfactory.nebius.com/v1",
        "NEBIUS_MODEL",
        "Qwen/Qwen3-235B-A22B-Instruct-2507",
    ),
    "openrouter": (
        "OPENROUTER_API_KEY",
        "OPENROUTER_BASE_URL",
        "https://openrouter.ai/api/v1",
        "OPENROUTER_MODEL",
        "deepseek/deepseek-chat-v3.1",
    ),
}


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
    _, _, _, model_var, default = PROVIDERS[provider]
    return os.environ.get(model_var, default)


def chat(
    provider: str, messages: list[dict], temperature: float = 0.7, max_tokens: int = 800, retries: int = 5
) -> str:
    """Return the assistant text of one chat completion; raises after `retries` failed attempts."""
    key_var, url_var, default_url, _, _ = PROVIDERS[provider]
    key = os.environ.get(key_var)
    if not key:
        raise RuntimeError(f"{key_var} is not set: put it in .env or the environment to use provider {provider!r}")
    base = os.environ.get(url_var, default_url).rstrip("/")
    body = {"model": model_name(provider), "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                choices = json.load(r).get("choices") or []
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
