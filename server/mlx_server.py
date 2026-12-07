#!/usr/bin/env python3
"""
OpenAI-compatible API server for MLX model (in-memory, single-flight generation)

Key features:
- Loads model once into memory.
- Serializes generation (one request at a time).
- Hard caps prompt size to avoid Metal OOM crashes.
- Correlates logs with Node via X-Request-Id and X-Story-Id headers.
- Supports OpenAI tool-calling protocol via Qwen2.5 chat template.
"""

from flask import Flask, request, jsonify, has_request_context
import os
import time
import json
import re
import sys
import uuid
import logging
import threading
import resource
from datetime import datetime

from mlx_lm import load, generate, stream_generate
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache, can_trim_prompt_cache

from prompt_cache import PromptCacheStore, adapter_signature
from loop_guard import consume_with_loop_guard

app = Flask(__name__)

# -----------------------------
# Logging
# -----------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

def rss_mb():
    # On macOS ru_maxrss is bytes (Linux is KB).
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1024 * 1024), 1)

def _caller_label():
    """Who sent this request: X-Caller if the client sets it, else a best-effort
    label (adapter name + User-Agent family) so unlabelled clients stay separable."""
    explicit = (request.headers.get("X-Caller") or "").strip()
    if explicit:
        return explicit[:80]
    adapter = os.path.basename((request.headers.get("X-Adapter-Path") or "").rstrip("/")) or "no-adapter"
    ua = (request.headers.get("User-Agent") or "unknown").split("/")[0][:24]
    return f"anon:{adapter}:{ua}"

def log_event(event, **fields):
    payload = {
        "ts": datetime.utcnow().isoformat() + "Z",
        "event": event,
        **fields
    }
    # Tag every event emitted while handling an HTTP request with its caller.
    if "caller" not in payload and has_request_context():
        try:
            payload["caller"] = _caller_label()
        except Exception:
            pass
    logging.info(json.dumps(payload))

# -----------------------------
# Config (override via env)
# -----------------------------
MODEL_NAME = os.getenv("LLM_MODEL", "mlx-community/Qwen2.5-7B-Instruct-4bit")
# Default adapter: none (the base model). Callers pick a LoRA per request with the X-Adapter-Path header.
ADAPTER_PATH = os.getenv("LLM_ADAPTER_PATH", "")
# The server has no authentication: it listens on localhost unless you set LLM_HOST deliberately.
HOST = os.getenv("LLM_HOST", "127.0.0.1")
PORT = int(os.getenv("LLM_PORT", "5050"))
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "600"))

# IMPORTANT: protects against Metal OOM due to giant prompts.
# Start conservative; raise later if stable.
MAX_PROMPT_CHARS = int(os.getenv("LLM_MAX_PROMPT_CHARS", "20000"))

# If you want truncation instead of rejection:
TRUNCATE_TOO_LARGE = os.getenv("LLM_TRUNCATE_TOO_LARGE", "0") == "1"

# -----------------------------
# Global model cache + locks
# -----------------------------
_model = None
_tokenizer = None
_current_adapter = ADAPTER_PATH  # tracks which adapter is loaded
_load_lock = threading.Lock()

# Serialize generation (queue requests) — also serializes adapter swaps
_gen_lock = threading.Lock()

# Prefix KV-cache reuse (see prompt_cache.py): prefill is ~3/4 of request time
# and prompts repeat a large instruction prefix. LLM_PROMPT_CACHE_MAX_TOKENS=0
# turns it off; ~57KB of KV per cached token for Qwen2.5-7B.
_prompt_cache = PromptCacheStore(
    max_tokens=int(os.getenv("LLM_PROMPT_CACHE_MAX_TOKENS", "48000")),
    min_reuse=int(os.getenv("LLM_PROMPT_CACHE_MIN_REUSE", "256")),
)
# Stop degenerate repetition loops early (see loop_guard.py); LLM_LOOP_GUARD=0 disables.
LOOP_GUARD = os.getenv("LLM_LOOP_GUARD", "1") != "0"
PREFILL_STEP_SIZE = int(os.getenv("LLM_PREFILL_STEP_SIZE", "2048"))  # mlx_lm default
_current_signature = ("", 0, 0)  # identity of the weights behind _model (set at load time)

# Generation is single-flight and large evidence-heavy prompts routinely take
# 90-300s, so an unbounded queue means late arrivals wait behind several such
# requests and burn minutes before their caller has usually already given up
# and retried. Reject fast past a small queue depth instead of piling on.
MAX_QUEUE_DEPTH = int(os.getenv("LLM_MAX_QUEUE_DEPTH", "3"))
_queue_state_lock = threading.Lock()
_queue_depth = 0

def _load_model(adapter_path):
    """Load model with the given adapter. Caller must hold _load_lock."""
    global _model, _tokenizer, _current_adapter
    global _current_signature
    t0 = time.time()
    log_event("model_load_start", model=MODEL_NAME, adapter=adapter_path, rss_mb=rss_mb())
    # Taken at load time, not request time: a retrained adapter promoted at the
    # same path after this load must not make stale-weight KV look current.
    _current_signature = adapter_signature(adapter_path)
    if adapter_path:
        _model, _tokenizer = load(MODEL_NAME, adapter_path=adapter_path)
    else:
        _model, _tokenizer = load(MODEL_NAME)
    _current_adapter = adapter_path
    log_event("model_load_end", model=MODEL_NAME, adapter=adapter_path, elapsed_sec=round(time.time() - t0, 3), rss_mb=rss_mb())

def get_model(adapter_path=None):
    global _model, _tokenizer, _current_adapter
    target = adapter_path or ADAPTER_PATH
    if _model is not None and _tokenizer is not None and _current_adapter == target:
        return _model, _tokenizer

    with _load_lock:
        if _model is None or _tokenizer is None or _current_adapter != target:
            _load_model(target)

    return _model, _tokenizer

def get_model_and_signature(adapter_path=None):
    """Like get_model, but also returns the weights signature consistent with the
    returned model (both read under the load lock)."""
    target = adapter_path or ADAPTER_PATH
    with _load_lock:
        if _model is None or _tokenizer is None or _current_adapter != target:
            _load_model(target)
        return _model, _tokenizer, _current_signature

def generate_text(model, tokenizer, prompt, max_tokens, **kwargs):
    """mlx_lm.generate, except a degenerate repetition loop is cut short.
    Returns (text, loop_unit_or_None)."""
    if not LOOP_GUARD:
        return generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, **kwargs), None
    stream = stream_generate(model, tokenizer, prompt, max_tokens=max_tokens, **kwargs)
    text, loop_unit, _segments = consume_with_loop_guard(stream)
    return text, loop_unit

def _encode_prompt(tokenizer, prompt):
    # Same special-token rule mlx_lm.stream_generate applies to a string prompt,
    # so cached and uncached paths tokenize identically.
    bos = getattr(tokenizer, "bos_token", None)
    add_special_tokens = bos is None or not prompt.startswith(bos)
    return tokenizer.encode(prompt, add_special_tokens=add_special_tokens)

def _cache_len(cache):
    return cache[0].offset

def _cache_trim(cache, n):
    trim_prompt_cache(cache, n)

def generate_with_prompt_cache(model, tokenizer, prompt, max_tokens, signature):
    """Returns (text, prompt_tokens, reused_tokens, loop_unit). Any cache problem
    falls back to the plain, uncached generation so a bug here can only cost speed."""
    if not _prompt_cache.enabled:
        out, loop_unit = generate_text(model, tokenizer, prompt, max_tokens)
        return out, None, 0, loop_unit
    try:
        tokens = _encode_prompt(tokenizer, prompt)
        key = (MODEL_NAME, signature)
        cache, reused = _prompt_cache.acquire(
            key, tokens, _cache_len, lambda: make_prompt_cache(model), _cache_trim
        )
        if reused == 0 and not can_trim_prompt_cache(cache):
            # e.g. a rotating cache: rewinding is unsupported, so don't store it.
            _prompt_cache.max_tokens = 0
            log_event("prompt_cache_disabled", reason="model cache is not trimmable")
            out, loop_unit = generate_text(model, tokenizer, prompt, max_tokens)
            return out, len(tokens), 0, loop_unit
        out, loop_unit = generate_text(
            model, tokenizer, tokens[reused:], max_tokens,
            prompt_cache=cache, prefill_step_size=PREFILL_STEP_SIZE,
        )
        _prompt_cache.release(key, tokens, cache, _cache_len, _cache_trim)
        return out, len(tokens), reused, loop_unit
    except Exception as e:
        log_event("prompt_cache_error", error=str(e))
        _prompt_cache.clear()
        out, loop_unit = generate_text(model, tokenizer, prompt, max_tokens)
        return out, None, 0, loop_unit

def normalize_content(content):
    """Convert content to a plain string regardless of whether it's str or list."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # OpenAI content-part array: [{"type": "text", "text": "..."}]
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(item.get("text", "") or item.get("content", ""))
            else:
                parts.append(str(item))
        return "\n".join(p for p in parts if p)
    return str(content)

def normalize_messages(messages):
    """Return a copy of messages with all content fields as plain strings."""
    result = []
    for msg in messages:
        m = dict(msg)
        m["content"] = normalize_content(m.get("content"))
        result.append(m)
    return result

def build_prompt_with_template(tokenizer, messages, tools=None):
    """
    Use the tokenizer's chat template to build the prompt string.
    Falls back to simple concatenation if apply_chat_template is unavailable.
    """
    norm = normalize_messages(messages)
    try:
        if tools and hasattr(tokenizer, "apply_chat_template"):
            prompt = tokenizer.apply_chat_template(
                norm,
                tools=tools,
                add_generation_prompt=True,
                tokenize=False
            )
        elif hasattr(tokenizer, "apply_chat_template"):
            prompt = tokenizer.apply_chat_template(
                norm,
                add_generation_prompt=True,
                tokenize=False
            )
        else:
            # Fallback: simple join
            parts = [m["content"] for m in norm if m.get("role") in ("system", "user") and m.get("content")]
            prompt = "\n\n".join(parts)
        return prompt
    except Exception as e:
        log_event("template_error", error=str(e))
        # Last-resort fallback
        parts = [m["content"] for m in norm if m.get("role") in ("system", "user") and m.get("content")]
        return "\n\n".join(parts)

# Qwen2.5 emits tool calls as:
#   <tool_call>\n{"name": "...", "arguments": {...}}\n</tool_call>
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

def parse_tool_calls(text):
    """
    Extract tool calls from Qwen2.5 output.
    Returns (tool_calls_list, remaining_text) or (None, text) if none found.
    """
    matches = TOOL_CALL_RE.findall(text)
    if not matches:
        return None, text

    tool_calls = []
    for raw in matches:
        try:
            obj = json.loads(raw)
            args = obj.get("arguments", obj.get("parameters", {}))
            tool_calls.append({
                "id": f"call_{uuid.uuid4().hex[:8]}",
                "type": "function",
                "function": {
                    "name": obj.get("name", "unknown"),
                    "arguments": json.dumps(args) if not isinstance(args, str) else args
                }
            })
        except json.JSONDecodeError:
            log_event("tool_call_parse_error", raw=raw[:200])

    # Strip tool_call tags from text
    remaining = TOOL_CALL_RE.sub("", text).strip()
    return tool_calls, remaining

# -----------------------------
# Routes
# -----------------------------
@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    # Correlation IDs from Node (if provided)
    request_id = request.headers.get("X-Request-Id") or str(uuid.uuid4())
    story_id = request.headers.get("X-Story-Id")

    adapter_path = request.headers.get("X-Adapter-Path") or None
    t0 = time.time()
    try:
        data = request.get_json(force=True)
        messages = data.get("messages", [])
        tools = data.get("tools")  # OpenAI tool definitions (list or None)

        if not messages:
            return jsonify({"error": "No messages provided", "request_id": request_id}), 400

        model, tokenizer = get_model(adapter_path=adapter_path)

        prompt = build_prompt_with_template(tokenizer, messages, tools=tools)

        # max_tokens override (optional)
        max_tokens = int(data.get("max_tokens", MAX_TOKENS))

        # Safety: prompt size protection
        prompt_len = len(prompt)
        if prompt_len > MAX_PROMPT_CHARS:
            if TRUNCATE_TOO_LARGE:
                prompt = prompt[-MAX_PROMPT_CHARS:]
                log_event(
                    "prompt_truncated",
                    request_id=request_id,
                    story_id=story_id,
                    original_chars=prompt_len,
                    new_chars=len(prompt),
                    rss_mb=rss_mb()
                )
            else:
                log_event(
                    "prompt_rejected",
                    request_id=request_id,
                    story_id=story_id,
                    prompt_chars=prompt_len,
                    max_prompt_chars=MAX_PROMPT_CHARS,
                    rss_mb=rss_mb()
                )
                return jsonify({
                    "error": f"prompt too large: {prompt_len} chars (max {MAX_PROMPT_CHARS})",
                    "request_id": request_id,
                    "story_id": story_id
                }), 413

        log_event(
            "request_start",
            request_id=request_id,
            story_id=story_id,
            prompt_chars=len(prompt),
            max_tokens=max_tokens,
            has_tools=bool(tools),
            rss_mb=rss_mb()
        )

        # Generation is single-flight and each call can take minutes on a
        # large prompt; reject fast once too many callers are already queued
        # rather than let this one wait behind them and likely time out
        # client-side before its turn ever comes.
        global _queue_depth
        with _queue_state_lock:
            if _queue_depth >= MAX_QUEUE_DEPTH:
                log_event(
                    "queue_full_rejected",
                    request_id=request_id,
                    story_id=story_id,
                    queue_depth=_queue_depth,
                    rss_mb=rss_mb()
                )
                return jsonify({
                    "error": f"server busy: {_queue_depth} requests already queued for generation",
                    "request_id": request_id,
                    "story_id": story_id
                }), 503
            _queue_depth += 1

        try:
            # Queue wait measurement
            t_queue = time.time()
            with _gen_lock:
                queue_wait = round(time.time() - t_queue, 3)
                if queue_wait > 0:
                    log_event("queue_wait", request_id=request_id, story_id=story_id, wait_sec=queue_wait, rss_mb=rss_mb())

                t_gen = time.time()
                log_event("gen_start", request_id=request_id, story_id=story_id, rss_mb=rss_mb())

                # Re-resolve under the generation lock: another request may have
                # swapped adapters while this one waited, and the cache key must
                # describe the weights actually used.
                model, tokenizer, signature = get_model_and_signature(adapter_path=adapter_path)
                out, prompt_tokens, reused_tokens, loop_unit = generate_with_prompt_cache(
                    model, tokenizer, prompt, max_tokens, signature
                )
                if loop_unit is not None:
                    log_event(
                        "loop_aborted",
                        request_id=request_id,
                        story_id=story_id,
                        completion_chars=len(out),
                        unit=loop_unit[:80],
                        elapsed_sec=round(time.time() - t_gen, 3)
                    )

                log_event(
                    "gen_end",
                    request_id=request_id,
                    story_id=story_id,
                    elapsed_sec=round(time.time() - t_gen, 3),
                    prompt_tokens=prompt_tokens,
                    reused_tokens=reused_tokens,
                    cache_entries=_prompt_cache.stats()["entries"],
                    cache_tokens=_prompt_cache.stats()["cached_tokens"],
                    rss_mb=rss_mb()
                )
        finally:
            with _queue_state_lock:
                _queue_depth -= 1

        response_text = out if isinstance(out, str) else str(out)
        elapsed = round(time.time() - t0, 3)

        # Log raw output for tool-enabled requests to help diagnose response format
        if tools:
            log_event("raw_output", request_id=request_id, text=response_text[:500])

        # Parse tool calls if tools were provided
        tool_calls, content_text = parse_tool_calls(response_text)

        if tool_calls:
            finish_reason = "tool_calls"
            message = {
                "role": "assistant",
                "content": content_text if content_text else None,
                "tool_calls": tool_calls
            }
            log_event(
                "tool_calls_extracted",
                request_id=request_id,
                story_id=story_id,
                count=len(tool_calls),
                names=[tc["function"]["name"] for tc in tool_calls]
            )
        else:
            # A cut-off repetition loop is an incomplete answer, not a clean stop.
            finish_reason = "length" if loop_unit is not None else "stop"
            # Use array content format (modern OpenAI spec) for tool-enabled requests
            # so the orchestrator recognises this as a text reply, not a tool call.
            if tools:
                message = {
                    "role": "assistant",
                    "content": [{"type": "text", "text": response_text}]
                }
            else:
                message = {"role": "assistant", "content": response_text}

        log_event(
            "request_end",
            request_id=request_id,
            story_id=story_id,
            ok=True,
            elapsed_sec=elapsed,
            completion_chars=len(response_text),
            finish_reason=finish_reason,
            rss_mb=rss_mb()
        )

        return jsonify({
            "id": f"mlx-{int(time.time())}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": MODEL_NAME,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": finish_reason
            }],
            "usage": {
                "prompt_tokens": len(prompt) // 4,
                "completion_tokens": len(response_text) // 4,
                "total_tokens": (len(prompt) + len(response_text)) // 4
            },
            "_meta": {
                "request_id": request_id,
                "story_id": story_id,
                "generation_time_sec": elapsed
            }
        })

    except Exception as e:
        log_event(
            "request_end",
            request_id=request_id,
            story_id=story_id,
            ok=False,
            error=str(e),
            rss_mb=rss_mb()
        )
        return jsonify({"error": str(e), "request_id": request_id, "story_id": story_id}), 500

@app.route("/v1/models", methods=["GET"])
def list_models():
    return jsonify({
        "object": "list",
        "data": [
            {
                "id": MODEL_NAME,
                "object": "model",
                "created": 1700000000,
                "owned_by": "local",
                "context_window": 131072,
                "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "1024"))
            }
        ]
    })

@app.route("/health", methods=["GET"])
def health():
    loaded = _model is not None
    return jsonify({
        "status": "ok",
        "model": MODEL_NAME,
        "adapter": _current_adapter,
        "model_loaded": loaded,
        "max_prompt_chars": MAX_PROMPT_CHARS,
        "truncate_too_large": TRUNCATE_TOO_LARGE,
        "tool_calling": True,
        "queue_depth": _queue_depth,
        "max_queue_depth": MAX_QUEUE_DEPTH,
        "prompt_cache": _prompt_cache.stats()
    })

if __name__ == "__main__":
    print("Starting MLX in-memory model server")
    print(f"Model:   {MODEL_NAME}")
    print(f"Adapter: {ADAPTER_PATH or '(none: base model)'}")
    print(f"Max prompt chars: {MAX_PROMPT_CHARS} (truncate={TRUNCATE_TOO_LARGE})")
    print("Tool calling: enabled (Qwen2.5 chat template)")
    print(f"Listening on http://{HOST}:{PORT}")
    app.run(host=HOST, port=PORT, debug=False)
