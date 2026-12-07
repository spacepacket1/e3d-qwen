import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import eval_adapters as E


class ScoringTests(unittest.TestCase):
    def test_wilson_interval_is_sane(self):
        lo, hi = E.wilson(15, 30)
        self.assertTrue(0.33 < lo < 0.35 and 0.65 < hi < 0.67, (lo, hi))
        self.assertEqual(E.wilson(0, 0), (0.0, 0.0))
        lo, hi = E.wilson(30, 30)
        self.assertTrue(lo > 0.88 and hi == 1.0 or hi > 0.999)

    def test_parse_json_distinguishes_raw_from_fenced(self):
        self.assertEqual(E.parse_json('{"a":1}'), ({"a": 1}, True, True))
        self.assertEqual(E.parse_json('```json\n{"a":1}\n```'), ({"a": 1}, False, True))
        self.assertEqual(E.parse_json("Sure! {\"a\":1}"), (None, False, False))
        self.assertEqual(E.parse_json(""), (None, False, False))

    def test_field_value(self):
        self.assertEqual(E.field_value({"action": " Hold "}, "action"), "hold")
        self.assertIs(E.field_value({"candidates": [1]}, "candidates:nonempty"), True)
        self.assertIs(E.field_value({"candidates": []}, "candidates:nonempty"), False)
        self.assertIsNone(E.field_value({"x": 1}, "action"))
        self.assertIsNone(E.field_value([1], "action"))

    def test_score(self):
        gold = json.dumps({"token": "A", "action": "hold", "reasoning": "r"})
        rows = [
            {"reply": json.dumps({"token": "A", "action": "HOLD", "reasoning": "x"}), "gold": gold, "finish": "stop"},
            {"reply": json.dumps({"token": "A", "action": "exit", "reasoning": "x"}), "gold": gold, "finish": "stop"},
            {"reply": "```json\n" + json.dumps({"token": "A", "action": "hold"}) + "\n```", "gold": gold, "finish": "stop"},
            {"reply": "not json at all", "gold": gold, "finish": "length"},
            {"reply": "", "gold": gold, "finish": "http_503"},
        ]
        s = E.score(rows, ["action"])
        self.assertEqual(s["n"], 5)
        self.assertEqual(s["json_valid"], 2)
        self.assertEqual(s["json_valid_after_fence"], 3)
        self.assertEqual(s["keys_ok"], 2)               # the fenced one is not raw-valid and misses 'reasoning'
        self.assertEqual(s["agree"]["action"], 2)       # agreement is on parsed content: fenced "hold" counts here,
                                                        # its format miss is reported by json_valid instead
        self.assertEqual(s["majority"]["action"], 5)
        self.assertEqual(s["length"], 1)

    def test_majority_baseline_uses_gold_distribution(self):
        mk = lambda a: json.dumps({"action": a})
        rows = [{"reply": mk("hold"), "gold": mk(g), "finish": "stop"} for g in ["hold", "hold", "exit", "trim"]]
        s = E.score(rows, ["action"])
        self.assertEqual((s["agree"]["action"], s["majority"]["action"]), (2, 2))


class FakeServer:
    """base replies correctly 1 time in 2; the adapter replies perfectly. Records headers it saw."""

    def __init__(self):
        self.seen, self.fail_503 = [], 0
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(200); self.end_headers()
                self.wfile.write(json.dumps({"queue_depth": 0}).encode())

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.seen.append((self.headers.get("X-Adapter-Path"), self.headers.get("X-Caller"), body))
                if outer.fail_503 > 0:
                    outer.fail_503 -= 1
                    self.send_response(503); self.end_headers(); return
                adapter = self.headers.get("X-Adapter-Path")
                want = body["messages"][-1]["content"]          # the user message carries the gold action
                action = want if (adapter or len(outer.seen) % 2) else "other"
                self.send_response(200); self.end_headers()
                self.wfile.write(json.dumps({"choices": [{"message": {"content": json.dumps({"action": action})},
                                                          "finish_reason": "stop"}]}).encode())

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def write_test_file(d, n=6):
    p = Path(d) / "test.jsonl"
    acts = ["hold", "exit", "trim"]
    p.write_text("".join(json.dumps({"messages": [
        {"role": "system", "content": "S"}, {"role": "user", "content": acts[i % 3]},
        {"role": "assistant", "content": json.dumps({"action": acts[i % 3]})}]}) + "\n" for i in range(n)))
    return p


class RunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.srv = FakeServer()
        self.addCleanup(self.srv.close)
        self.data = write_test_file(self.d)
        (self.d / "adapter").mkdir()

    def argv(self, *extra):
        return ["--server", self.srv.url, "--samples", "6", "--out", str(self.d / "out.jsonl"),
                "--agent", f"harvest={self.data},{self.d / 'adapter'},agree:action", *extra]

    def test_base_pass_sends_no_adapter_header_and_adapter_pass_sends_it(self):
        self.assertEqual(E.main(self.argv()), 0)
        base = [s for s in self.srv.seen if s[0] is None]
        adapter = [s for s in self.srv.seen if s[0]]
        self.assertEqual((len(base), len(adapter)), (6, 6))
        self.assertEqual({s[0] for s in adapter}, {str(self.d / "adapter")})
        self.assertEqual({s[1] for s in self.srv.seen}, {"e3d-qwen-eval"})
        # the gold answer must never be sent to the model
        for _, _, body in self.srv.seen:
            self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
            self.assertEqual((body["temperature"], body["max_tokens"]), (0, 6000))
        # base ran entirely before adapter (fewest model reloads)
        order = ["adapter" if s[0] else "base" for s in self.srv.seen]
        self.assertEqual(order, ["base"] * 6 + ["adapter"] * 6)
        rows = [json.loads(l) for l in (self.d / "out.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 12)
        adapter_rows = E.score([r for r in rows if r["config"] == "adapter"], ["action"])
        self.assertEqual(adapter_rows["agree"]["action"], 6)

    def test_no_adapter_pass(self):
        self.assertEqual(E.main(self.argv("--no-adapter-pass")), 0)
        self.assertTrue(all(s[0] is None for s in self.srv.seen))
        self.assertEqual(len(self.srv.seen), 6)

    def test_503_is_retried_not_counted_as_a_wrong_answer(self):
        self.srv.fail_503 = 1
        orig = E.time.sleep
        E.time.sleep = lambda s: None
        self.addCleanup(setattr, E.time, "sleep", orig)
        E.main(self.argv("--no-adapter-pass", "--samples", "3"))
        rows = [json.loads(l) for l in (self.d / "out.jsonl").read_text().splitlines()]
        self.assertEqual([r["finish"] for r in rows], ["stop"] * 3)

    def test_missing_adapter_dir_is_refused_before_anything_runs(self):
        argv = self.argv()
        argv[argv.index("--agent") + 1] = f"harvest={self.data},{self.d / 'nope'},agree:action"
        with self.assertRaises(SystemExit):
            E.main(argv)
        self.assertEqual(self.srv.seen, [])

    def test_bad_agent_spec(self):
        with self.assertRaises(SystemExit):
            E.parse_agent("harvest=onlyone")
        with self.assertRaises(SystemExit):
            E.parse_agent("h=a,b,action")


class PauseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.srv = FakeServer()
        self.addCleanup(self.srv.close)

    def test_flag_created_and_removed_even_on_error(self):
        with self.assertRaises(RuntimeError):
            with E.Pause(str(self.d), poll=0.01, server=self.srv.url):
                self.assertTrue((self.d / "MAINTENANCE").exists())
                raise RuntimeError("boom")
        self.assertFalse((self.d / "MAINTENANCE").exists())

    def test_foreign_flag_is_left_alone(self):
        (self.d / "MAINTENANCE").write_text("human")
        with E.Pause(str(self.d), poll=0.01, server=self.srv.url):
            pass
        self.assertEqual((self.d / "MAINTENANCE").read_text(), "human")

    def test_waits_for_active_window_then_proceeds(self):
        (self.d / "WINDOW_ACTIVE").write_text(f"{os.getpid()} job now\n")
        threading.Timer(0.3, lambda: (self.d / "WINDOW_ACTIVE").unlink()).start()
        with E.Pause(str(self.d), poll=0.05, server=self.srv.url):
            self.assertFalse((self.d / "WINDOW_ACTIVE").exists())

    def test_timeout_removes_flag_and_runs_nothing(self):
        (self.d / "WINDOW_ACTIVE").write_text(f"{os.getpid()} job now\n")
        with self.assertRaises(SystemExit):
            with E.Pause(str(self.d), poll=0.05, timeout=1, server=self.srv.url):
                self.fail("should not get here")
        self.assertFalse((self.d / "MAINTENANCE").exists())

    def test_no_pause_dir_touches_nothing(self):
        with E.Pause(None):
            pass


if __name__ == "__main__":
    unittest.main()
