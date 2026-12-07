#!/usr/bin/env python3
"""Weekly (or whenever) retraining run: gate, pause the scheduler, free the GPU, train, bring the server back.

Replaces cron_train_agents.sh. Order of events:

  1. disk space check
  2. for each agent: run its extract_command, then ask training_gate.decide() whether new data justifies a
     retrain (FORCE_TRAIN=1, MIN_NEW_REAL_EXAMPLES and MAX_TRAINING_AGE_DAYS still work). Nothing to do -> exit 0
     with the server untouched.
  3. create state/MAINTENANCE (the scheduler starts no new window while it exists) and wait until no window is
     running and the server queue is empty for three polls in a row (drain_timeout_seconds cap, then proceed)
  4. stop the server's launchd agent so training gets the memory (skipped if server_label is empty)
  5. train each selected agent (train_adapter.train_agent)
  6. start the server again, wait for /health, then remove MAINTENANCE - but only if this run created it

The MAINTENANCE flag is removed on every exit path, including Ctrl-C and errors.

  run_training.py --config training.toml [agent ...] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_adapter as T  # noqa: E402
from train_adapter import log  # noqa: E402
from training_gate import decide, last_trained_entry  # noqa: E402

LAUNCHCTL = "launchctl"
QUIET_POLLS_NEEDED = 3


# ----------------------------------------------------------------------------- gate

def gate(s: T.TrainSettings, a: T.Agent, now: datetime) -> tuple[bool, str]:
    current = None
    try:
        current = json.loads((s.data_dir / a.name / "label_dist.json").read_text()).get("real_count")
    except (OSError, ValueError):
        pass
    return decide(
        a.name, current, last_trained_entry(str(s.runs_log), a.name), now,
        min_new=int(os.environ.get("MIN_NEW_REAL_EXAMPLES", 50)),
        max_age_days=int(os.environ.get("MAX_TRAINING_AGE_DAYS", 21)),
        force=os.environ.get("FORCE_TRAIN") == "1",
    )


# ----------------------------------------------------------------------------- server + scheduler control

def _domain(label: str) -> str:
    return f"gui/{os.getuid()}/{label}"


def server_loaded(label: str) -> bool:
    return subprocess.run([LAUNCHCTL, "print", _domain(label)], capture_output=True).returncode == 0


def server_plist(s: T.TrainSettings) -> Path:
    return Path(s.server_plist).expanduser() if s.server_plist else \
        Path.home() / "Library" / "LaunchAgents" / f"{s.server_label}.plist"


def stop_server(s: T.TrainSettings) -> bool:
    """Returns True if it was running and has been stopped (so we know to start it again)."""
    if not s.server_label or not server_loaded(s.server_label):
        return False
    log(f"stopping {s.server_label} to free memory")
    subprocess.run([LAUNCHCTL, "bootout", _domain(s.server_label)], check=False)
    time.sleep(10)
    return True


def start_server(s: T.TrainSettings) -> None:
    plist = server_plist(s)
    log(f"starting {s.server_label}")
    r = subprocess.run([LAUNCHCTL, "bootstrap", f"gui/{os.getuid()}", str(plist)], capture_output=True, text=True)
    if r.returncode != 0:
        log(f"WARNING: launchctl bootstrap {plist} failed: {r.stderr.strip()}")


def health(url: str) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return json.loads(r.read().decode())
    except Exception:
        return None


def wait_for_health(url: str, seconds: int = 300, poll: float = 5) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if health(url) is not None:
            return True
        time.sleep(poll)
    return False


def window_is_active(marker: Path) -> bool:
    """WINDOW_ACTIVE holds '<pid> <name> <iso>'. A marker whose pid is gone is stale, not active."""
    try:
        pid = int(marker.read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def drain(s: T.TrainSettings, poll: float = 10) -> bool:
    """Wait for the running window and the server queue to go quiet. True = quiet, False = timed out."""
    deadline = time.monotonic() + s.drain_timeout_seconds
    quiet = 0
    while time.monotonic() < deadline:
        h = health(s.health_url)
        depth = 0 if h is None else h.get("queue_depth", 0)   # server down counts as quiet
        if not window_is_active(s.active_marker) and depth == 0:
            quiet += 1
            if quiet >= QUIET_POLLS_NEEDED:
                return True
        else:
            quiet = 0
        time.sleep(poll)
    return False


class Maintenance:
    """Context manager for state/MAINTENANCE. Never removes a flag a human put there."""

    def __init__(self, s: T.TrainSettings):
        self.flag = s.maintenance_flag
        self.owned = False

    def __enter__(self):
        self.flag.parent.mkdir(parents=True, exist_ok=True)
        if self.flag.exists():
            log(f"{self.flag} already exists (set by someone else); leaving it in place afterwards")
        else:
            self.flag.write_text(f"run_training pid={os.getpid()} since {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n")
            self.owned = True
            log(f"MAINTENANCE set ({self.flag}); the scheduler starts no new windows")
        return self

    def __exit__(self, *exc):
        if self.owned:
            self.flag.unlink(missing_ok=True)
            self.owned = False
            log("MAINTENANCE removed; the scheduler resumes")
        return False


# ----------------------------------------------------------------------------- main

def write_status(s: T.TrainSettings, results: dict, reason: str = "") -> None:
    s.state_dir.mkdir(parents=True, exist_ok=True)
    body = {"ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "results": results}
    if reason:
        body["reason"] = reason
    s.status_file.write_text(json.dumps(body, indent=2) + "\n")


def run(s: T.TrainSettings, agents: list[T.Agent], dry_run: bool = False) -> int:
    free_gb = shutil.disk_usage(s.home).free / 1e9
    log(f"free disk: {free_gb:.0f} GB")
    if free_gb < s.min_free_gb:
        log(f"ERROR: need {s.min_free_gb} GB free, have {free_gb:.0f}; not training")
        return 1

    now = datetime.now(timezone.utc)
    selected, skipped = [], {}
    for a in agents:
        if not T.extract(s, a):
            log(f"{a.name}: extraction failed; not gating, will not train this agent")
            skipped[a.name] = "extraction failed"
            continue
        ok, why = gate(s, a, now)
        log(f"gate {a.name}: {'train' if ok else 'skip'}: {why}")
        if ok:
            selected.append(a)
        else:
            skipped[a.name] = why

    if not selected:
        log("nothing worth retraining; the server stays up")
        if not dry_run:
            write_status(s, {n: "skipped" for n in skipped}, "; ".join(f"{k}: {v}" for k, v in skipped.items()))
        return 1 if any(v == "extraction failed" for v in skipped.values()) else 0
    if dry_run:
        log(f"dry run: would train {[a.name for a in selected]}; nothing changed")
        return 0

    results: dict[str, str] = {n: "skipped" for n in skipped}
    stopped = False
    try:
        with Maintenance(s):
            if drain(s):
                log("server is quiet; proceeding")
            else:
                log(f"WARNING: server did not go quiet within {s.drain_timeout_seconds}s; proceeding anyway")
            stopped = stop_server(s)
            try:
                for a in selected:
                    results[a.name] = T.train_agent(s, a, do_extract=False)
                    log(f"{a.name}: {results[a.name]}")
            finally:
                if stopped:
                    start_server(s)
                    if not wait_for_health(s.health_url):
                        log(f"WARNING: {s.health_url} did not answer after restart; releasing MAINTENANCE anyway")
    finally:
        write_status(s, results)
    log("summary: " + json.dumps(results))
    return 0 if all(v in ("ok", "skipped") for v in results.values()) else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("agents", nargs="*", help="agent names (default: all)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true", help="extract and gate only; stop nothing, train nothing")
    args = ap.parse_args(argv)
    try:
        s, agents = T.load_config(args.config)
    except T.ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    if args.agents:
        bad = [n for n in args.agents if n not in {a.name for a in agents}]
        if bad:
            print(f"unknown agent(s) {bad}", file=sys.stderr)
            return 2
        agents = [a for a in agents if a.name in args.agents]
    return run(s, agents, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
