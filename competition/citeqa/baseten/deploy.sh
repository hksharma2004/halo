#!/usr/bin/env bash
# Push the Baseten deployment for <hf-user>/citeqa-qwen3-4b. Needs `truss` (uv tool install truss) and BASETEN_API_KEY;
# add the HF token as the Baseten secret `hf_access_token` while the model repo is private.
set -euo pipefail
user="${1:?usage: deploy.sh <hf-user>}"
work="$(mktemp -d)"
sed "s#HF_USER#${user}#g" "$(dirname "$0")/config.yaml" > "$work/config.yaml"
cd "$work" && truss push --publish --remote baseten
