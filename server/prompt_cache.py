"""Prefix KV-cache reuse for the single-flight MLX server.

Prefill dominates latency here: median request is ~14k tokens in, ~300 out, and
prefill runs at roughly 160 tok/s (see llm_server.err.log analysis, 2026-10-26).
Agent prompts repeat a large instruction/schema prefix, so for each request we
find a cached KV state whose token prefix matches the new prompt, rewind it to
the shared length, and prefill only the new tail.

Correctness rules this module enforces:
  * a cached state is only reused for the exact same model weights: entries are
    keyed by an adapter *signature* (path + file mtime/size), so promoting a
    retrained adapter at the same path never reuses stale KV;
  * at least one token is always re-processed (generation needs fresh logits);
  * entries are stored rewound to exactly the prompt length (generated tokens
    trimmed off), and an entry whose cache length disagrees with its recorded
    tokens is discarded rather than trusted;
  * total cached tokens stay under a budget (KV is ~57KB/token for Qwen2.5-7B,
    so 48k tokens ~ 2.7GB), evicting least-recently-used first.

The store is pure Python (cache objects are opaque, handled via callables) so
the policy is unit-testable without MLX. Not thread-safe: the server calls it
only while holding its generation lock.
"""
import os
from collections import OrderedDict

DEFAULT_MAX_TOKENS = 48_000
DEFAULT_MIN_REUSE = 256


def common_prefix_len(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def adapter_signature(adapter_path):
    """Identifies the adapter weights, not just their location: retraining
    promotes a new adapter at the same path."""
    if not adapter_path:
        return ("", 0, 0)
    weights = os.path.join(adapter_path, "adapters.safetensors")
    try:
        st = os.stat(weights)
        return (adapter_path, st.st_mtime_ns, st.st_size)
    except OSError:
        return (adapter_path, 0, 0)


class PromptCacheStore:
    def __init__(self, max_tokens=DEFAULT_MAX_TOKENS, min_reuse=DEFAULT_MIN_REUSE):
        self.max_tokens = int(max_tokens)
        self.min_reuse = int(min_reuse)
        self._entries = OrderedDict()  # id -> {"key", "tokens", "cache"}; oldest first
        self._next_id = 0

    @property
    def enabled(self):
        return self.max_tokens > 0

    def total_tokens(self):
        return sum(len(e["tokens"]) for e in self._entries.values())

    def stats(self):
        return {"entries": len(self._entries), "cached_tokens": self.total_tokens(), "max_tokens": self.max_tokens}

    def acquire(self, key, tokens, cache_length, make_cache, trim):
        """Returns (cache, reused) where the first `reused` tokens are already in
        `cache` and tokens[reused:] must be processed. The entry is removed from
        the store while in use; hand it back with release().

        cache_length(cache) -> int, trim(cache, n) -> None rewinds n tokens.
        """
        best_id, best_len = None, 0
        for entry_id, entry in self._entries.items():
            if entry["key"] != key:
                continue
            n = common_prefix_len(entry["tokens"], tokens)
            if n > best_len:
                best_id, best_len = entry_id, n

        # Always leave at least one token to process.
        best_len = min(best_len, len(tokens) - 1)
        if best_id is None or best_len < self.min_reuse:
            return make_cache(), 0

        entry = self._entries.pop(best_id)
        cache = entry["cache"]
        try:
            if cache_length(cache) != len(entry["tokens"]):
                raise ValueError("cache length disagrees with recorded tokens")
            excess = len(entry["tokens"]) - best_len
            if excess > 0:
                trim(cache, excess)
            if cache_length(cache) != best_len:
                raise ValueError("cache did not rewind to the requested length")
        except Exception:
            return make_cache(), 0
        return cache, best_len

    def release(self, key, tokens, cache, cache_length, trim):
        """Stores `cache` as the state for exactly `tokens` (trimming off any
        generated tokens first). Silently drops it if it cannot be made exact or
        does not fit the budget."""
        if not self.enabled or len(tokens) > self.max_tokens:
            return False
        try:
            excess = cache_length(cache) - len(tokens)
            if excess > 0:
                trim(cache, excess)
            if cache_length(cache) != len(tokens):
                return False
        except Exception:
            return False
        self._entries[self._next_id] = {"key": key, "tokens": list(tokens), "cache": cache}
        self._next_id += 1
        while self.total_tokens() > self.max_tokens and self._entries:
            self._entries.popitem(last=False)
        return True

    def clear(self):
        self._entries.clear()
