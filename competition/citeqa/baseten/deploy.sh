#!/usr/bin/env bash
# Push the Baseten deployment of hksharma2004/citeqa-qwen3-4b-grpo-h1-wc. Needs the Truss CLI (uv tool install truss),
# BASETEN_API_KEY in the environment, and the model repo public, since config.yaml pulls its weights from the Hub.
set -euo pipefail
cd "$(dirname "$0")"
truss push --publish --remote baseten
