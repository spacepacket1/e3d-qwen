#!/usr/bin/env python3
"""The smallest possible extract hook for train_adapter.py / run_training.py.

Reads a JSONL file of training examples (one JSON object per line, in whatever format mlx_lm accepts for your
fine-tune: {"messages": [...]} or {"text": "..."}), shuffles it with a fixed seed and splits it into
train/valid/test under $DATA_DIR, then writes label_dist.json so the training gate knows how many real examples
there are. Write your own hook the same way for your own data source (database, API, log files).

  example_extract.py --input examples.jsonl [--output-dir DIR] [--valid 0.1] [--test 0.1] [--seed 7]
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path


def split(rows, valid, test, seed):
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    n_valid = int(len(rows) * valid)
    n_test = int(len(rows) * test)
    return rows[n_valid + n_test:], rows[:n_valid], rows[n_valid:n_valid + n_test]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", default=os.environ.get("DATA_DIR"))
    ap.add_argument("--valid", type=float, default=0.1)
    ap.add_argument("--test", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    if not args.output_dir:
        sys.exit("no --output-dir and $DATA_DIR is not set")
    src = Path(os.path.expanduser(args.input))
    if not src.exists():
        sys.exit(f"input not found: {src}")
    rows = []
    for i, line in enumerate(src.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            json.loads(line)
        except ValueError:
            sys.exit(f"{src}:{i}: not valid JSON")
        rows.append(line)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train, valid, test = split(rows, args.valid, args.test, args.seed)
    for name, part in (("train", train), ("valid", valid), ("test", test)):
        (out / f"{name}.jsonl").write_text("".join(r + "\n" for r in part))
    (out / "label_dist.json").write_text(json.dumps({"real_count": len(rows), "synth_count": 0, "synth_ratio": 0.0}))
    print(f"{len(rows)} examples -> train {len(train)}, valid {len(valid)}, test {len(test)} in {out}")


if __name__ == "__main__":
    main()
