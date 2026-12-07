#!/usr/bin/env python3
"""Train one LoRA adapter per agent with mlx_lm, safely.

Replaces the per-agent bash scripts (train_scout_adapter.sh, train_harvest_adapter.sh, train_maps_adapter.sh),
which were copies of each other with a few names changed. Everything that differed is now a setting in
training.toml. The steps are unchanged:

  1. run the agent's extract_command (your data hook; skipped with --no-extract)
  2. check data_dir/<agent>/train.jsonl exists and has at least min_train_examples lines
  3. train into <adapter>.new using a generated mlx_lm config (the live adapter is never touched)
  4. evaluate on test.jsonl; if the test loss is more than regression_tolerance (default 5%) worse than the
     last run that was promoted, throw the new adapter away (status "rolled_back")
  5. otherwise rename the live adapter to <adapter>_backup_<timestamp> and rename the new one into place
     (rename is atomic, so the server never sees a half-written adapter)
  6. append a line to runs_log (training_runs.jsonl), which training_gate.py reads

Standard library only. Python 3.11+.

  train_adapter.py check --config training.toml
  train_adapter.py train --config training.toml [agent ...] [--no-extract]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scheduler"))
from e3d_qwen_scheduler import _expand, load_env_file, log  # noqa: E402  (shared config helpers)

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    sys.exit("e3d-qwen training needs Python 3.11+ (tomllib). Try: /opt/homebrew/bin/python3")

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
SETTINGS_KEYS = {"state_dir", "runs_log", "adapters_dir", "data_dir", "model", "health_url", "min_free_gb",
                 "mlx_lora_command", "regression_tolerance", "server_label", "server_plist",
                 "drain_timeout_seconds", "path"}
AGENT_KEYS = {"name", "adapter_name", "extract_command", "cwd", "env", "env_file", "min_train_examples",
              "max_seq_length", "num_epochs", "learning_rate", "batch_size", "rank", "scale", "dropout",
              "save_every", "steps_per_report", "steps_per_eval", "grad_checkpoint"}


class ConfigError(Exception):
    pass


@dataclass
class TrainSettings:
    home: Path
    state_dir: Path
    runs_log: Path
    adapters_dir: Path
    data_dir: Path
    model: str = "mlx-community/Qwen2.5-7B-Instruct-4bit"
    health_url: str = "http://127.0.0.1:5050/health"
    min_free_gb: int = 10
    mlx_lora_command: list[str] = field(default_factory=lambda: ["mlx_lm.lora"])
    regression_tolerance: float = 0.05
    server_label: str = ""
    server_plist: str = ""
    drain_timeout_seconds: int = 2700
    path: str | None = None

    @property
    def maintenance_flag(self) -> Path:
        return self.state_dir / "MAINTENANCE"

    @property
    def active_marker(self) -> Path:
        return self.state_dir / "WINDOW_ACTIVE"

    @property
    def status_file(self) -> Path:
        return self.state_dir / "last_training_status.json"


@dataclass
class Agent:
    name: str
    adapter_name: str
    extract_command: list[str] = field(default_factory=list)
    cwd: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    env_file: str | None = None
    min_train_examples: int = 10
    max_seq_length: int = 2048
    num_epochs: int = 3
    learning_rate: float = 5e-6
    batch_size: int = 1
    rank: int = 8
    scale: float = 20.0
    dropout: float = 0.0
    save_every: int = 200
    steps_per_report: int = 10
    steps_per_eval: int = 100
    grad_checkpoint: bool = True


# ----------------------------------------------------------------------------- config

def load_config(path: str | Path) -> tuple[TrainSettings, list[Agent]]:
    path = Path(path)
    try:
        raw = tomllib.loads(path.read_text())
    except FileNotFoundError:
        raise ConfigError(f"config not found: {path}")
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}")

    env = dict(os.environ)
    env.setdefault("E3D_QWEN_HOME", str(path.resolve().parent.parent))
    sec = raw.get("training", {})
    unknown = set(sec) - SETTINGS_KEYS
    if unknown:
        raise ConfigError(f"[training]: unknown key(s) {sorted(unknown)}")
    home = Path(env["E3D_QWEN_HOME"]).expanduser()

    def p(key: str, default: str) -> Path:
        return Path(_expand(str(sec.get(key, default)), env)).expanduser()

    kw: dict = {}
    for key in ("model", "health_url", "server_label", "server_plist", "path"):
        if key in sec:
            kw[key] = str(sec[key])
    for key in ("min_free_gb", "drain_timeout_seconds"):
        if key in sec:
            kw[key] = int(sec[key])
    if "regression_tolerance" in sec:
        kw["regression_tolerance"] = float(sec["regression_tolerance"])
        if kw["regression_tolerance"] < 0:
            raise ConfigError("regression_tolerance must be >= 0")
    if "mlx_lora_command" in sec:
        cmd = sec["mlx_lora_command"]
        if not (isinstance(cmd, list) and cmd and all(isinstance(c, str) for c in cmd)):
            raise ConfigError("mlx_lora_command must be a non-empty list of strings")
        kw["mlx_lora_command"] = cmd
    settings = TrainSettings(
        home=home,
        state_dir=p("state_dir", "${E3D_QWEN_HOME}/state"),
        runs_log=p("runs_log", "${E3D_QWEN_HOME}/state/training_runs.jsonl"),
        adapters_dir=p("adapters_dir", "${E3D_QWEN_HOME}/adapters"),
        data_dir=p("data_dir", "${E3D_QWEN_HOME}/data"),
        **kw,
    )

    agents: list[Agent] = []
    seen: set[str] = set()
    for i, a in enumerate(raw.get("agent", []), 1):
        unknown = set(a) - AGENT_KEYS
        if unknown:
            raise ConfigError(f"agent #{i}: unknown key(s) {sorted(unknown)}")
        name = a.get("name", "")
        if not NAME_RE.match(str(name)):
            raise ConfigError(f"agent #{i}: name must match {NAME_RE.pattern} (got {name!r})")
        if name in seen:
            raise ConfigError(f"duplicate agent name {name!r}")
        seen.add(name)
        ec = a.get("extract_command", [])
        if not (isinstance(ec, list) and all(isinstance(c, str) for c in ec)):
            raise ConfigError(f"agent {name}: extract_command must be a list of strings")
        if not isinstance(a.get("env", {}), dict):
            raise ConfigError(f"agent {name}: env must be a table")
        a = dict(a)
        a.setdefault("adapter_name", f"{name}_v1")
        if not re.match(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", str(a["adapter_name"])):
            raise ConfigError(f"agent {name}: adapter_name has odd characters: {a['adapter_name']!r}")
        agents.append(Agent(**a))
    if not agents:
        raise ConfigError("no [[agent]] entries")
    return settings, agents


# ----------------------------------------------------------------------------- pieces (all unit-tested)

def render_mlx_config(s: TrainSettings, a: Agent, data: Path, adapter_path: Path) -> str:
    """The mlx_lm.lora config as YAML. Written by hand: every value is a number, bool, or a path-like string."""
    def q(v: str) -> str:
        return json.dumps(v)  # JSON strings are valid YAML scalars
    lines = [
        f"model: {q(s.model)}",
        "train: true",
        f"data: {q(str(data))}",
        f"adapter_path: {q(str(adapter_path))}",
        "fine_tune_type: lora",
        f"batch_size: {a.batch_size}",
        f"num_epochs: {a.num_epochs}",
        f"learning_rate: {a.learning_rate!r}",
        f"save_every: {a.save_every}",
        f"steps_per_report: {a.steps_per_report}",
        f"steps_per_eval: {a.steps_per_eval}",
        f"max_seq_length: {a.max_seq_length}",
        f"grad_checkpoint: {str(a.grad_checkpoint).lower()}",
        "lora_parameters:",
        f"  rank: {a.rank}",
        f"  dropout: {a.dropout!r}",
        f"  scale: {a.scale!r}",
    ]
    return "\n".join(lines) + "\n"


def parse_eval_loss(output: str) -> float | None:
    """First number on the first line containing 'test loss' (case-insensitive), like the old grep chain."""
    for line in output.splitlines():
        if "test loss" in line.lower():
            m = re.search(r"\d+\.\d+", line)
            if m:
                return float(m.group())
    return None


def previous_ok_loss(runs_log: Path, agent: str) -> float | None:
    last = None
    try:
        for line in runs_log.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("agent") == agent and row.get("status") == "ok" and row.get("eval_loss") is not None:
                last = float(row["eval_loss"])
    except FileNotFoundError:
        pass
    return last


def is_regression(new: float | None, prev: float | None, tolerance: float) -> bool:
    return new is not None and prev is not None and new > prev * (1 + tolerance)


def count_lines(path: Path) -> int:
    try:
        with open(path, "rb") as f:
            return sum(1 for line in f if line.strip())
    except FileNotFoundError:
        return 0


def agent_env(s: TrainSettings, a: Agent) -> dict[str, str]:
    env = dict(os.environ)
    env["E3D_QWEN_HOME"] = str(s.home)
    if s.path:
        env["PATH"] = s.path + os.pathsep + env.get("PATH", "")
    if a.env_file:
        ef = _expand(a.env_file, env)
        if os.path.exists(ef):
            env.update(load_env_file(ef))
        else:
            log(f"WARNING: agent {a.name}: env_file {ef} not found; continuing without it")
    for k, v in a.env.items():
        env[k] = _expand(v, env)
    env.update({"AGENT": a.name, "DATA_DIR": str(s.data_dir / a.name), "TRAINING_DATA_ROOT": str(s.data_dir)})
    return env


def extract(s: TrainSettings, a: Agent) -> bool:
    """Run the agent's data hook. The hook must leave train/valid/test.jsonl in $DATA_DIR (= data_dir/<agent>)."""
    if not a.extract_command:
        log(f"{a.name}: no extract_command; using whatever is already in {s.data_dir / a.name}")
        return True
    env = agent_env(s, a)
    cwd = _expand(a.cwd, env) if a.cwd else str(s.home)
    (s.data_dir / a.name).mkdir(parents=True, exist_ok=True)
    log(f"{a.name}: extracting training data: {' '.join(a.extract_command)}")
    try:
        r = subprocess.run(a.extract_command, env=env, cwd=cwd)
    except OSError as e:
        log(f"{a.name}: extract_command could not start: {e}")
        return False
    if r.returncode != 0:
        log(f"{a.name}: extract_command exited {r.returncode}")
    return r.returncode == 0


def _append_run(s: TrainSettings, entry: dict) -> None:
    s.runs_log.parent.mkdir(parents=True, exist_ok=True)
    with open(s.runs_log, "a") as f:
        f.write(json.dumps(entry) + "\n")


def train_agent(s: TrainSettings, a: Agent, *, do_extract: bool = True) -> str:
    """Returns 'ok', 'rolled_back', 'skipped' (not enough data) or 'failed' (extract/train/eval crashed).
    Only 'ok' and 'rolled_back' write a runs_log line, as before."""
    t0 = datetime.now(timezone.utc)
    data = s.data_dir / a.name
    adapter = s.adapters_dir / a.adapter_name
    staging = adapter.with_name(adapter.name + ".new")
    staging_cfg = s.state_dir / f"train_config_{a.name}.staging.yaml"
    log(f"=== {a.name} adapter training ===")

    if do_extract and not extract(s, a):
        return "failed"

    n_train = count_lines(data / "train.jsonl")
    if n_train < a.min_train_examples:
        log(f"{a.name}: {n_train} training examples in {data / 'train.jsonl'} "
            f"(need {a.min_train_examples}); skipping, adapter unchanged")
        return "skipped"
    n_valid, n_test = count_lines(data / "valid.jsonl"), count_lines(data / "test.jsonl")
    log(f"{a.name}: examples - train {n_train}, valid {n_valid}, test {n_test}")

    if staging.exists():
        log(f"{a.name}: removing leftover {staging} from an aborted run")
        shutil.rmtree(staging)
    s.state_dir.mkdir(parents=True, exist_ok=True)
    s.adapters_dir.mkdir(parents=True, exist_ok=True)
    staging_cfg.write_text(render_mlx_config(s, a, data, staging))

    env = agent_env(s, a)
    lora = s.mlx_lora_command

    def cleanup() -> None:
        shutil.rmtree(staging, ignore_errors=True)
        staging_cfg.unlink(missing_ok=True)

    log(f"{a.name}: training (config {staging_cfg})")
    try:
        if subprocess.run([*lora, "--config", str(staging_cfg)], env=env, cwd=s.home).returncode != 0:
            log(f"{a.name}: training command failed; adapter unchanged")
            cleanup()
            return "failed"
        ev = subprocess.run([*lora, "--config", str(staging_cfg), "--test"], env=env, cwd=s.home,
                            capture_output=True, text=True)
    except OSError as e:
        log(f"{a.name}: could not run {lora[0]}: {e}")
        cleanup()
        return "failed"
    output = (ev.stdout or "") + (ev.stderr or "")
    print(output, flush=True)
    if ev.returncode != 0:
        log(f"{a.name}: evaluation failed (exit {ev.returncode}); adapter unchanged")
        cleanup()
        return "failed"

    if not staging.is_dir():
        log(f"{a.name}: the trainer exited 0 but wrote no adapter at {staging}; adapter unchanged")
        cleanup()
        return "failed"

    new_loss = parse_eval_loss(output)
    prev_loss = previous_ok_loss(s.runs_log, a.name)
    if new_loss is None:
        log(f"{a.name}: WARNING could not read a test loss; skipping the regression check")
    status = "ok"
    if is_regression(new_loss, prev_loss, s.regression_tolerance):
        log(f"{a.name}: regression: loss {new_loss} > previous {prev_loss} by more than "
            f"{s.regression_tolerance:.0%}; discarding the new adapter, {adapter} is untouched")
        cleanup()
        status = "rolled_back"
    else:
        if adapter.exists():
            backup = adapter.with_name(f"{adapter.name}_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
            log(f"{a.name}: keeping the current adapter as {backup.name}")
            adapter.rename(backup)
        staging.rename(adapter)
        staging_cfg.unlink(missing_ok=True)
        log(f"{a.name}: promoted new adapter to {adapter}")

    label = {}
    try:
        label = json.loads((data / "label_dist.json").read_text())
    except (OSError, ValueError):
        pass
    _append_run(s, {
        "ts": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "agent": a.name,
        "adapter_version": f"{a.adapter_name}_{t0.strftime('%Y%m%d')}",
        "eval_loss": new_loss,
        "examples_train": n_train, "examples_valid": n_valid, "examples_test": n_test,
        "duration_sec": int((datetime.now(timezone.utc) - t0).total_seconds()),
        "status": status,
        "real_count": label.get("real_count"),
        "synth_count": label.get("synth_count"),
        "synth_ratio": label.get("synth_ratio"),
        "label_distribution": label.get("label_distribution"),
    })
    return status


# ----------------------------------------------------------------------------- CLI

def cmd_check(s: TrainSettings, agents: list[Agent]) -> int:
    warn = 0
    print(f"home={s.home}\nadapters={s.adapters_dir}\ndata={s.data_dir}\nruns_log={s.runs_log}\nmodel={s.model}")
    if shutil.which(s.mlx_lora_command[0], path=s.path or None) is None and not os.path.exists(s.mlx_lora_command[0]):
        print(f"WARNING: {s.mlx_lora_command[0]} not found (pip install -r requirements.txt, or activate the venv)")
        warn += 1
    for a in agents:
        print(f"- {a.name}: adapter {a.adapter_name}, max_seq_length {a.max_seq_length}, "
              f"extract: {' '.join(a.extract_command) or '(none; data must already exist)'}")
        if not a.extract_command and not (s.data_dir / a.name / "train.jsonl").exists():
            print(f"  WARNING: no extract_command and no {s.data_dir / a.name / 'train.jsonl'}")
            warn += 1
    print(f"{len(agents)} agent(s), {warn} warning(s)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["check", "train"])
    ap.add_argument("agents", nargs="*", help="agent names (default: all)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--no-extract", action="store_true", help="use the data already in data_dir")
    args = ap.parse_args(argv)
    try:
        s, agents = load_config(args.config)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    if args.agents:
        known = {a.name for a in agents}
        bad = [n for n in args.agents if n not in known]
        if bad:
            print(f"unknown agent(s) {bad}; known: {sorted(known)}", file=sys.stderr)
            return 2
        agents = [a for a in agents if a.name in args.agents]
    if args.command == "check":
        return cmd_check(s, agents)
    results = {a.name: train_agent(s, a, do_extract=not args.no_extract) for a in agents}
    print(json.dumps(results))
    return 0 if all(v in ("ok", "skipped") for v in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
