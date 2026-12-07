import os
import tempfile
import unittest
from prompt_cache import PromptCacheStore, adapter_signature, common_prefix_len


class FakeCache:
    def __init__(self, n=0):
        self.n = n

def length(c): return c.n
def trim(c, k): c.n -= k
def make(): return FakeCache(0)

def run(store, key, tokens, generated=5):
    """Mimics the server: acquire, 'process' the tail + generation, release."""
    cache, reused = store.acquire(key, tokens, length, make, trim)
    cache.n += (len(tokens) - reused) + generated
    store.release(key, tokens, cache, length, trim)
    return reused

KEY = ("/a", 1, 1)
BASE = list(range(1000))


class Store(unittest.TestCase):
    def test_common_prefix(self):
        self.assertEqual(common_prefix_len([1, 2, 3], [1, 2, 9]), 2)
        self.assertEqual(common_prefix_len([], [1]), 0)

    def test_first_request_is_a_miss_then_same_prefix_hits(self):
        s = PromptCacheStore()
        self.assertEqual(run(s, KEY, BASE + [7] * 50), 0)
        # Same 1000-token prefix, different tail.
        self.assertEqual(run(s, KEY, BASE + [8] * 80), 1000)

    def test_identical_prompt_still_reprocesses_one_token(self):
        s = PromptCacheStore()
        p = BASE + [5]
        run(s, KEY, p)
        self.assertEqual(run(s, KEY, p), len(p) - 1)

    def test_entry_is_stored_rewound_to_the_prompt_not_the_generation(self):
        s = PromptCacheStore()
        p = BASE
        cache, _ = s.acquire(KEY, p, length, make, trim)
        cache.n = len(p) + 300  # prompt + 300 generated tokens
        s.release(KEY, p, cache, length, trim)
        self.assertEqual(s.total_tokens(), len(p))
        self.assertEqual(s._entries[0]["cache"].n, len(p))

    def test_different_adapter_signature_never_shares(self):
        s = PromptCacheStore()
        run(s, ("/a", 1, 1), BASE + [1])
        self.assertEqual(run(s, ("/a", 2, 1), BASE + [2]), 0)  # same path, retrained weights

    def test_small_overlap_is_not_worth_reusing_and_keeps_the_old_entry(self):
        s = PromptCacheStore(min_reuse=256)
        run(s, KEY, BASE)
        other = BASE[:100] + [9999] * 500
        self.assertEqual(run(s, KEY, other), 0)
        self.assertEqual(len(s._entries), 2)  # old one survives for its own prompt type
        self.assertEqual(run(s, KEY, BASE + [1]), 1000)

    def test_picks_the_longest_matching_entry(self):
        s = PromptCacheStore(min_reuse=10)
        run(s, KEY, list(range(500)) + [1])
        run(s, KEY, [7] * 400 + [2])
        self.assertEqual(run(s, KEY, list(range(500)) + [3]), 500)

    def test_budget_evicts_least_recently_used(self):
        s = PromptCacheStore(max_tokens=2500, min_reuse=10)
        run(s, KEY, [1] * 1000)
        run(s, KEY, [2] * 1000)
        run(s, KEY, [3] * 1000)  # total 3000 > 2500 -> evict the [1]*1000 entry
        self.assertLessEqual(s.total_tokens(), 2500)
        self.assertEqual(run(s, KEY, [2] * 1000 + [9]), 1000)
        self.assertEqual(run(s, KEY, [1] * 1000 + [9]), 0)

    def test_prompt_larger_than_budget_is_not_stored(self):
        s = PromptCacheStore(max_tokens=500)
        run(s, KEY, list(range(800)))
        self.assertEqual(s.total_tokens(), 0)

    def test_disabled_store_never_stores_or_hits(self):
        s = PromptCacheStore(max_tokens=0)
        self.assertEqual(run(s, KEY, BASE), 0)
        self.assertEqual(run(s, KEY, BASE + [1]), 0)

    def test_corrupt_entry_falls_back_to_a_fresh_cache(self):
        s = PromptCacheStore(min_reuse=10)
        run(s, KEY, BASE)
        s._entries[0]["cache"].n = 5  # disagrees with recorded tokens
        self.assertEqual(run(s, KEY, BASE + [1]), 0)

    def test_trim_failure_falls_back(self):
        s = PromptCacheStore(min_reuse=10)
        run(s, KEY, BASE)
        def bad_trim(c, k): raise RuntimeError("not trimmable")
        cache, reused = s.acquire(KEY, BASE[:500] + [4], length, make, bad_trim)
        self.assertEqual(reused, 0)

    def test_adapter_signature_changes_when_weights_change(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(adapter_signature(""), ("", 0, 0))
            w = os.path.join(d, "adapters.safetensors")
            open(w, "wb").write(b"a" * 10)
            a = adapter_signature(d)
            open(w, "wb").write(b"b" * 11)
            os.utime(w, ns=(1, 1))
            self.assertNotEqual(a, adapter_signature(d))


if __name__ == "__main__":
    unittest.main()
