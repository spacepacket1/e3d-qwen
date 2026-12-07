#!/usr/bin/env bash
# Start the e3d-qwen MLX server. Everything is overridable by environment (launchd sets these from the plist).
set -euo pipefail
HOME_DIR="${E3D_QWEN_HOME:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$HOME_DIR/server"
# shellcheck disable=SC1091
[[ -f "$HOME_DIR/.venv/bin/activate" ]] && source "$HOME_DIR/.venv/bin/activate"

export LLM_MODEL="${LLM_MODEL:-mlx-community/Qwen2.5-7B-Instruct-4bit}"
export LLM_ADAPTER_PATH="${LLM_ADAPTER_PATH:-}"             # empty = base model; callers choose per request
export LLM_MAX_PROMPT_CHARS="${LLM_MAX_PROMPT_CHARS:-200000}"  # guards against Metal OOM on giant prompts
export LLM_MAX_TOKENS="${LLM_MAX_TOKENS:-6000}"

# Run the server directly (single process). Under gunicorn, forked workers lose Metal's XPC connection to the
# shader compiler and fail on their first request ("Unable to build metal library from source").
exec python3 mlx_server.py
