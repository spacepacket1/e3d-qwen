#!/usr/bin/env python3
"""Does a harness's task work on the BASE model, and how much does its LoRA adapter add?

Takes held-out examples (the test.jsonl your training hook produced: {"messages": [system, user, assistant]}),
sends each one's system+user messages to the running Qwen server twice - once with no adapter (the base
model) and once with the agent's adapter - and scores the answers against the gold assistant message:

  json_valid   the reply parses as JSON (raw; and again after stripping a ```json fence)
  keys_ok      the reply has every top-level key the gold answer has
  agree:<f>    the reply's field f equals the gold's (use f:nonempty for "list is non-empty")
  majority     accuracy of always answering the most common gold value: the number to beat
  length       replies that hit max_tokens

Proportions come with 95% Wilson intervals; with ~30 examples they are wide, so read them as such.

It generates on the GPU, so it must not overlap a scheduler window. --pause-dir DIR does what training does:
creates DIR/MAINTENANCE (only if absent), waits for DIR/WINDOW_ACTIVE to clear and the server queue to be empty,
runs, and removes the flag it created on every exit path.

  eval_adapters.py --server http://127.0.0.1:5050 --pause-dir state \\
      --agent scout=data/scout/test.jsonl,adapters/scout_v1,agree:candidates:nonempty \\
      --agent harvest=data/harvest/test.jsonl,adapters/harvest_v1,agree:action \\
      --samples 30 --out results.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


# ----------------------------------------------------------------------------- scoring (unit-tested)

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - m) / d, (c + m) / d)


def parse_json(text: str) -> tuple[object | None, bool, bool]:
    """Returns (value, valid_raw, valid_after_fence_strip)."""
    t = text.strip()
    try:
        return json.loads(t), True, True
    except ValueError:
        pass
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", t, re.S)
    if m:
        try:
            return json.loads(m.group(1)), False, True
        except ValueError:
            pass
    return None, False, False


def field_value(obj: object, spec: str):
    """spec 'action' -> obj['action'] (lower-cased if str); 'candidates:nonempty' -> bool(obj['candidates'])."""
    name, _, mode = spec.partition(":")
    if not isinstance(obj, dict) or name not in obj:
        return None
    v = obj[name]
    if mode == "nonempty":
        return bool(v)
    return v.strip().lower() if isinstance(v, str) else v


def score(rows: list[dict], compare: list[str]) -> dict:
    """rows: [{'reply': str, 'gold': str, 'finish': str}]. Pure function; no I/O."""
    n = len(rows)
    out = {"n": n, "json_valid": 0, "json_valid_after_fence": 0, "keys_ok": 0, "length": 0,
           "agree": {c: 0 for c in compare}, "majority": {}}
    gold_vals = {c: collections.Counter() for c in compare}
    for r in rows:
        pred, raw_ok, fenced_ok = parse_json(r["reply"])
        gold, _, _ = parse_json(r["gold"])
        out["json_valid"] += raw_ok
        out["json_valid_after_fence"] += fenced_ok
        out["length"] += r.get("finish") == "length"
        if isinstance(pred, dict) and isinstance(gold, dict) and set(gold) <= set(pred):
            out["keys_ok"] += 1
        for c in compare:
            g = field_value(gold, c)
            gold_vals[c][repr(g)] += 1
            if g is not None and field_value(pred, c) == g:
                out["agree"][c] += 1
    for c in compare:
        top = gold_vals[c].most_common(1)
        out["majority"][c] = (top[0][1] if top else 0)
    return out


def fmt(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.0%} (95% CI {lo:.0%}-{hi:.0%})" if n else "n/a"


# ----------------------------------------------------------------------------- server I/O

def health(server: str) -> dict | None:
    try:
        with urllib.request.urlopen(server + "/health", timeout=10) as r:
            return json.loads(r.read().decode())
    except Exception:
        return None


def chat(server: str, model: str, messages: list[dict], adapter: str | None, caller: str,
         max_tokens: int, retries: int = 6) -> dict:
    body = json.dumps({"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0}).encode()
    headers = {"Content-Type": "application/json", "X-Caller": caller}
    if adapter:
        headers["X-Adapter-Path"] = adapter
    for attempt in range(retries):
        t0 = time.monotonic()
        try:
            req = urllib.request.Request(server + "/v1/chat/completions", data=body, headers=headers)
            with urllib.request.urlopen(req, timeout=1200) as r:
                d = json.loads(r.read().decode())
            ch = d["choices"][0]
            return {"reply": ch["message"].get("content") or "", "finish": ch.get("finish_reason"),
                    "sec": time.monotonic() - t0}
        except urllib.error.HTTPError as e:
            if e.code == 503 and attempt < retries - 1:       # queue full: back off, it is not our failure
                time.sleep(15 * (attempt + 1))
                continue
            return {"reply": "", "finish": f"http_{e.code}", "sec": time.monotonic() - t0}
        except Exception as e:                                  # noqa: BLE001
            return {"reply": "", "finish": f"error:{type(e).__name__}", "sec": time.monotonic() - t0}
    return {"reply": "", "finish": "http_503", "sec": 0.0}


class Pause:
    """DIR/MAINTENANCE is held for the duration; never removes a flag somebody else created."""

    def __init__(self, d: str | None, quiet_polls: int = 3, timeout: int = 2700, poll: float = 10, server: str = ""):
        self.dir, self.owned, self.quiet_polls, self.timeout, self.poll, self.server = \
            (Path(d) if d else None), False, quiet_polls, timeout, poll, server

    def _active(self) -> bool:
        try:
            pid = int((self.dir / "WINDOW_ACTIVE").read_text().split()[0])
            os.kill(pid, 0)
            return True
        except (OSError, ValueError, IndexError):
            return False

    def __enter__(self):
        if not self.dir:
            return self
        self.dir.mkdir(parents=True, exist_ok=True)
        flag = self.dir / "MAINTENANCE"
        if not flag.exists():
            flag.write_text(f"eval_adapters pid={os.getpid()}\n")
            self.owned = True
            print(f"[pause] created {flag}", flush=True)
        else:
            print(f"[pause] {flag} already exists (not mine); will leave it", flush=True)
        deadline, quiet = time.monotonic() + self.timeout, 0
        while time.monotonic() < deadline:
            h = health(self.server)
            depth = 0 if h is None else h.get("queue_depth", 0)
            quiet = quiet + 1 if (not self._active() and depth == 0) else 0
            if quiet >= self.quiet_polls:
                print("[pause] scheduler idle and server queue empty", flush=True)
                return self
            time.sleep(self.poll)
        self.__exit__()
        raise SystemExit("server did not go quiet in time; nothing was run")

    def __exit__(self, *exc):
        if self.owned:
            (self.dir / "MAINTENANCE").unlink(missing_ok=True)
            self.owned = False
            print("[pause] removed MAINTENANCE", flush=True)
        return False


# ----------------------------------------------------------------------------- main

def load_samples(path: str, n: int, seed: int) -> list[dict]:
    rows = [json.loads(l) for l in Path(os.path.expanduser(path)).read_text().splitlines() if l.strip()]
    rows = [r for r in rows if len(r.get("messages", [])) >= 3 and r["messages"][-1]["role"] == "assistant"]
    random.Random(seed).shuffle(rows)
    return rows[:n]


def parse_agent(spec: str) -> dict:
    name, _, rest = spec.partition("=")
    parts = rest.split(",")
    if not name or len(parts) < 3:
        raise SystemExit(f"--agent {spec!r}: want name=test.jsonl,adapter_dir,agree:FIELD[,agree:FIELD2]")
    compare = []
    for p in parts[2:]:
        if not p.startswith("agree:"):
            raise SystemExit(f"--agent {spec!r}: {p!r} should start with agree:")
        compare.append(p[len("agree:"):])
    return {"name": name, "data": parts[0], "adapter": os.path.abspath(os.path.expanduser(parts[1])), "compare": compare}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--server", default="http://127.0.0.1:5050")
    ap.add_argument("--model", default="mlx-community/Qwen2.5-7B-Instruct-4bit")
    ap.add_argument("--agent", action="append", required=True, help="name=test.jsonl,adapter_dir,agree:FIELD[,...]")
    ap.add_argument("--samples", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--caller", default="e3d-qwen-eval")
    ap.add_argument("--pause-dir", help="the scheduler's state_dir: pause new windows and wait for idle")
    ap.add_argument("--out", help="write every reply to this JSONL file")
    ap.add_argument("--no-adapter-pass", action="store_true", help="base model only")
    ap.add_argument("--max-minutes", type=float, default=60, help="stop generating after this long")
    args = ap.parse_args(argv)

    agents = [parse_agent(a) for a in args.agent]
    for a in agents:
        a["rows"] = load_samples(a["data"], args.samples, args.seed)
        if not a["rows"]:
            raise SystemExit(f"{a['name']}: no usable examples in {a['data']}")
        if not args.no_adapter_pass and not Path(a["adapter"]).is_dir():
            raise SystemExit(f"{a['name']}: adapter dir not found: {a['adapter']} (use --no-adapter-pass)")
    if health(args.server) is None:
        raise SystemExit(f"no answer from {args.server}/health")

    results: dict[tuple[str, str], list[dict]] = {}
    out = open(args.out, "w") if args.out else None
    deadline = time.monotonic() + args.max_minutes * 60
    passes = [("base", None)] if args.no_adapter_pass else [("base", None), ("adapter", "adapter")]
    try:
        with Pause(args.pause_dir, server=args.server):
            for label, use in passes:                       # all base first, then each adapter: fewest model reloads
                for a in agents:
                    got = []
                    for i, r in enumerate(a["rows"]):
                        if time.monotonic() > deadline:
                            print(f"[stop] --max-minutes reached during {a['name']}/{label}", flush=True)
                            break
                        msgs = [m for m in r["messages"] if m["role"] != "assistant"]
                        res = chat(args.server, args.model, msgs, a["adapter"] if use else None,
                                   args.caller, args.max_tokens)
                        res["gold"] = r["messages"][-1]["content"]
                        got.append(res)
                        if out:
                            out.write(json.dumps({"agent": a["name"], "config": label, "i": i, **res}) + "\n")
                            out.flush()
                        print(f"  {a['name']:8} {label:7} {i + 1:3}/{len(a['rows'])} {res['sec']:5.1f}s {res['finish']}", flush=True)
                    results[(a["name"], label)] = got
    finally:
        if out:
            out.close()

    print("\n=== results ===")
    for a in agents:
        for label, _ in passes:
            rows = results.get((a["name"], label), [])
            if not rows:
                continue
            s = score(rows, a["compare"])
            errs = sum(1 for r in rows if r["finish"].startswith(("http_", "error:")))
            lat = statistics.median(r["sec"] for r in rows)
            print(f"\n{a['name']} / {label}  (n={s['n']}, transport errors={errs}, median {lat:.1f}s)")
            print(f"  json_valid      {fmt(s['json_valid'], s['n'])}   after fence strip: {s['json_valid_after_fence']}/{s['n']}")
            print(f"  keys_ok         {fmt(s['keys_ok'], s['n'])}")
            for c in a["compare"]:
                print(f"  agree:{c:<14}{fmt(s['agree'][c], s['n'])}   majority-class baseline {s['majority'][c] / s['n']:.0%}")
            print(f"  hit max_tokens  {s['length']}/{s['n']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
