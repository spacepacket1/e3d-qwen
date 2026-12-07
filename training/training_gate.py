#!/usr/bin/env python3
"""Decide whether an agent's LoRA adapter is worth retraining right now.

Retraining on (nearly) the same data cannot produce a better adapter, it only
re-rolls eval noise against a lucky baseline -- and cron_train_agents.sh unloads
the LLM server for the whole run (~2h scout, ~50min harvest). From 2026-06 to
2026-10, 66 of 99 training hours were runs that got rolled back, and harvest
retrained six times on an unchanged 1,842-example set.

Policy: train when the extracted *real* example count has grown by at least
MIN_NEW_REAL_EXAMPLES since the last run that actually trained (any status,
including rolled_back -- that run already consumed its data), or when the last
run is older than MAX_AGE_DAYS (labels can change without the count moving).
FORCE_TRAIN=1 overrides. Prints "train: <reason>" or "skip: <reason>", exits 0
for train and 10 for skip so shell callers can branch without parsing.
"""
import json
import os
import sys
from datetime import datetime, timezone

DEFAULT_MIN_NEW = 50
DEFAULT_MAX_AGE_DAYS = 21


def last_trained_entry(runs_log, agent):
    entry = None
    try:
        with open(runs_log) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get("agent") == agent and row.get("real_count") is not None:
                    entry = row
    except FileNotFoundError:
        pass
    return entry


def decide(agent, current_real, last_entry, now, min_new=DEFAULT_MIN_NEW, max_age_days=DEFAULT_MAX_AGE_DAYS, force=False):
    """Returns (should_train, reason)."""
    if force:
        return True, "FORCE_TRAIN set"
    if current_real is None:
        return True, "no current real_count available; not gating"
    if last_entry is None:
        return True, "no previous training run recorded"

    last_real = int(last_entry["real_count"])
    grown = int(current_real) - last_real
    try:
        last_ts = datetime.fromisoformat(str(last_entry["ts"]).replace("Z", "+00:00"))
        age_days = (now - last_ts).total_seconds() / 86400
    except (KeyError, ValueError):
        age_days = None

    if grown >= min_new:
        return True, f"{grown} new real examples since the last run (>= {min_new})"
    if age_days is not None and age_days >= max_age_days:
        return True, f"last run was {age_days:.0f} days ago (>= {max_age_days}); refreshing despite only {grown} new examples"
    age = "unknown age" if age_days is None else f"{age_days:.0f}d ago"
    return False, f"only {grown} new real examples since the last run ({age}); need >= {min_new} or a run older than {max_age_days}d"


def main(argv):
    if len(argv) != 2:
        print("usage: training_gate.py <agent>", file=sys.stderr)
        return 2
    agent = argv[1]
    base = os.path.dirname(os.path.abspath(__file__))
    runs_log = os.environ.get("TRAINING_RUNS_LOG", os.path.join(base, "training_runs.jsonl"))
    label_dist_path = os.environ.get("TRAINING_LABEL_DIST", os.path.join(base, "data", agent, "label_dist.json"))
    try:
        with open(label_dist_path) as f:
            current_real = json.load(f).get("real_count")
    except (OSError, ValueError):
        current_real = None

    should, reason = decide(
        agent,
        current_real,
        last_trained_entry(runs_log, agent),
        datetime.now(timezone.utc),
        min_new=int(os.environ.get("MIN_NEW_REAL_EXAMPLES", DEFAULT_MIN_NEW)),
        max_age_days=int(os.environ.get("MAX_TRAINING_AGE_DAYS", DEFAULT_MAX_AGE_DAYS)),
        force=os.environ.get("FORCE_TRAIN") == "1",
    )
    print(("train: " if should else "skip: ") + reason)
    return 0 if should else 10


if __name__ == "__main__":
    sys.exit(main(sys.argv))
