#!/usr/bin/env python3
"""e3d-qwen window scheduler.

One local Qwen server can only generate for one job at a time, so jobs take turns. This runs the
jobs listed in a TOML file in time slices ("windows"): each tick it picks the window whose slice
matches the clock, runs it at most once per hour (or per N-minute bucket), and never starts a new
window while a maintenance flag file exists.

Semantics (kept identical to the bash runner this replaces, so existing state files keep working):
  * exclusive windows are evaluated in file order; the FIRST one whose time rule matches owns the
    tick. If it already ran this hour nothing else runs (a later window does not fall through).
  * background windows (exclusive = false) are checked every tick, before the exclusive chain.
  * a window that fails or times out is still recorded as run for that hour (no retry storm).
  * a window interrupted by SIGTERM/SIGINT is NOT recorded, so it runs again after a restart.

Requires Python 3.11+ (tomllib). Standard library only.

  e3d_qwen_scheduler.py check --config windows.toml        validate, show warnings
  e3d_qwen_scheduler.py plan  --config windows.toml [--at "YYYY-MM-DD HH:MM"]
  e3d_qwen_scheduler.py tick  --config windows.toml        run one tick now and exit
  e3d_qwen_scheduler.py run   --config windows.toml        the daemon loop (what launchd runs)
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised only on Python < 3.11
    sys.exit("e3d-qwen scheduler needs Python 3.11+ (tomllib). Try: /opt/homebrew/bin/python3")

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
SETTINGS_KEYS = {"state_dir", "health_url", "health_wait_seconds", "tick_seconds",
                 "maintenance_poll_seconds", "history", "path"}
WINDOW_KEYS = {"name", "command", "exclusive", "minutes", "hours", "every_minutes",
               "wait_for_health", "cwd", "env", "env_file", "timeout_minutes"}


class ConfigError(Exception):
    pass


@dataclass
class Settings:
    state_dir: Path
    health_url: str = "http://127.0.0.1:5050/health"
    health_wait_seconds: int = 300
    tick_seconds: int = 60
    maintenance_poll_seconds: int = 15
    history: int = 96
    path: str | None = None

    @property
    def maintenance_flag(self) -> Path:
        return self.state_dir / "MAINTENANCE"

    @property
    def active_marker(self) -> Path:
        return self.state_dir / "WINDOW_ACTIVE"

    @property
    def state_file(self) -> Path:
        return self.state_dir / "windows.state"


@dataclass
class Window:
    name: str
    command: list[str]
    exclusive: bool = True
    minutes: tuple[int, int] = (0, 60)          # half-open [start, end) minute of the hour
    hours: tuple[int, ...] | None = None        # None = every hour
    every_minutes: int | None = None            # run once per N-minute bucket instead of once per hour
    wait_for_health: bool = True
    cwd: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    env_file: str | None = None
    timeout_minutes: float = 0                  # 0 = no limit


def log(msg: str) -> None:
    print(f"[{datetime.now().astimezone().strftime('%Y-%m-%dT%H:%M:%S%z')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- config

def _expand(value: str, env: dict[str, str]) -> str:
    value = os.path.expanduser(value)
    return re.sub(r"\$\{(\w+)\}|\$(\w+)",
                  lambda m: env.get(m.group(1) or m.group(2), m.group(0)), value)


def load_config(path: str | Path) -> tuple[Settings, list[Window]]:
    try:
        raw = tomllib.loads(Path(path).read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ConfigError(f"cannot read {path}: {e}") from e
    extra = set(raw) - {"scheduler", "window"}
    if extra:
        raise ConfigError(f"unknown top-level key(s): {', '.join(sorted(extra))}")
    s = raw.get("scheduler", {})
    bad = set(s) - SETTINGS_KEYS
    if bad:
        raise ConfigError(f"[scheduler] unknown key(s): {', '.join(sorted(bad))}")
    state_dir = s.get("state_dir") or os.environ.get("E3D_QWEN_STATE_DIR") or "~/.local/state/e3d-qwen"
    settings = Settings(state_dir=Path(_expand(state_dir, dict(os.environ))))
    for k, typ in (("health_url", str), ("health_wait_seconds", int), ("tick_seconds", int),
                   ("maintenance_poll_seconds", int), ("history", int), ("path", str)):
        if k in s:
            if not isinstance(s[k], typ) or isinstance(s[k], bool):
                raise ConfigError(f"[scheduler] {k} must be {typ.__name__}")
            setattr(settings, k, s[k])
    if settings.tick_seconds < 1 or settings.history < 1:
        raise ConfigError("[scheduler] tick_seconds and history must be >= 1")

    windows: list[Window] = []
    seen: set[str] = set()
    for i, w in enumerate(raw.get("window", []), 1):
        where = f"window #{i}" + (f" ({w['name']})" if isinstance(w.get("name"), str) else "")
        bad = set(w) - WINDOW_KEYS
        if bad:
            raise ConfigError(f"{where}: unknown key(s): {', '.join(sorted(bad))}")
        name = w.get("name")
        if not isinstance(name, str) or not NAME_RE.match(name):
            raise ConfigError(f"{where}: name must match [a-z0-9][a-z0-9-]*")
        if name in seen:
            raise ConfigError(f"{where}: duplicate name")
        seen.add(name)
        cmd = w.get("command")
        if not (isinstance(cmd, list) and cmd and all(isinstance(c, str) and c for c in cmd)):
            raise ConfigError(f"{where}: command must be a non-empty list of strings (no shell; use "
                              f'["bash","-lc","..."] if you need one)')
        win = Window(name=name, command=cmd)
        if "exclusive" in w:
            if not isinstance(w["exclusive"], bool):
                raise ConfigError(f"{where}: exclusive must be true/false")
            win.exclusive = w["exclusive"]
        if "minutes" in w:
            m = w["minutes"]
            if not (isinstance(m, list) and len(m) == 2 and all(isinstance(x, int) for x in m)
                    and 0 <= m[0] < m[1] <= 60):
                raise ConfigError(f"{where}: minutes must be [start, end] with 0 <= start < end <= 60")
            win.minutes = (m[0], m[1])
        if "hours" in w:
            h = w["hours"]
            if not (isinstance(h, list) and h and all(isinstance(x, int) and 0 <= x <= 23 for x in h)):
                raise ConfigError(f"{where}: hours must be a non-empty list of 0-23")
            win.hours = tuple(sorted(set(h)))
        if "every_minutes" in w:
            e = w["every_minutes"]
            if not (isinstance(e, int) and not isinstance(e, bool) and 1 <= e <= 60):
                raise ConfigError(f"{where}: every_minutes must be 1-60")
            win.every_minutes = e
        for k in ("wait_for_health",):
            if k in w:
                if not isinstance(w[k], bool):
                    raise ConfigError(f"{where}: {k} must be true/false")
                setattr(win, k, w[k])
        for k in ("cwd", "env_file"):
            if k in w:
                if not isinstance(w[k], str):
                    raise ConfigError(f"{where}: {k} must be a string")
                setattr(win, k, w[k])
        if "env" in w:
            e = w["env"]
            if not (isinstance(e, dict) and all(isinstance(v, str) for v in e.values())):
                raise ConfigError(f"{where}: env must be a table of strings")
            win.env = dict(e)
        if "timeout_minutes" in w:
            t = w["timeout_minutes"]
            if not (isinstance(t, (int, float)) and not isinstance(t, bool) and t >= 0):
                raise ConfigError(f"{where}: timeout_minutes must be >= 0")
            win.timeout_minutes = float(t)
        windows.append(win)
    return settings, windows


# ----------------------------------------------------------------------------- selection

def matches(w: Window, now: datetime) -> bool:
    return w.minutes[0] <= now.minute < w.minutes[1] and (w.hours is None or now.hour in w.hours)


def run_key(w: Window, now: datetime) -> str:
    """State key. Same shape as the bash runner's: '2026120619-maps' / '2026120619-corp-fitsignal-b2'."""
    key = f"{now.strftime('%Y%m%d%H')}-{w.name}"
    if w.every_minutes:
        key += f"-b{now.minute // w.every_minutes}"
    return key


def select(windows: list[Window], now: datetime) -> tuple[list[Window], Window | None, list[Window]]:
    """-> (background windows to check, the exclusive window that owns this tick, shadowed exclusive ones)."""
    background = [w for w in windows if not w.exclusive and matches(w, now)]
    hits = [w for w in windows if w.exclusive and matches(w, now)]
    return background, (hits[0] if hits else None), hits[1:]


class State:
    def __init__(self, path: Path, history: int):
        self.path, self.history = path, history
        try:
            self.keys = [l.strip() for l in path.read_text().splitlines() if l.strip()]
        except OSError:
            self.keys = []

    def has(self, key: str) -> bool:
        return key in self.keys

    def add(self, key: str) -> None:
        self.keys = (self.keys + [key])[-self.history:]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".windows.state.")
        with os.fdopen(fd, "w") as f:
            f.write("\n".join(self.keys) + "\n")
        os.replace(tmp, self.path)


# ----------------------------------------------------------------------------- running

def load_env_file(path: str) -> dict[str, str]:
    """KEY=VALUE lines (optional `export `, optional matching quotes, # comments). No shell expansion."""
    out: dict[str, str] = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = re.sub(r"^export\s+", "", line)
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        out[k.strip()] = v
    return out


def build_env(settings: Settings, w: Window) -> dict[str, str]:
    env = dict(os.environ)
    if settings.path:
        env["PATH"] = settings.path + os.pathsep + env.get("PATH", "")
    if w.env_file:
        p = _expand(w.env_file, env)
        if os.path.exists(p):
            env.update(load_env_file(p))
        else:
            log(f"WARNING: window {w.name}: env_file {p} not found; continuing without it")
    for k, v in w.env.items():
        env[k] = _expand(v, env)
    return env


def wait_for_health(settings: Settings, stop: threading.Event) -> None:
    deadline = time.monotonic() + settings.health_wait_seconds
    while time.monotonic() < deadline and not stop.is_set():
        try:
            with urllib.request.urlopen(settings.health_url, timeout=30):
                return
        except Exception:
            stop.wait(10)
    if not stop.is_set():
        log(f"WARNING: {settings.health_url} did not answer within {settings.health_wait_seconds}s; continuing anyway.")


def _kill_group(proc: subprocess.Popen) -> None:
    for sig, grace in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            continue


def run_window(settings: Settings, w: Window, stop: threading.Event) -> tuple[int, str]:
    """Run one window to completion. Returns (exit code, outcome) with outcome in ok/failed/timeout/stopped."""
    env = build_env(settings, w)
    cwd = _expand(w.cwd, env) if w.cwd else None
    settings.state_dir.mkdir(parents=True, exist_ok=True)
    settings.active_marker.write_text(f"{os.getpid()} {w.name} {datetime.now().astimezone().isoformat(timespec='seconds')}\n")
    t0 = time.monotonic()
    log(f"window {w.name} start")
    try:
        try:
            proc = subprocess.Popen(w.command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, start_new_session=True)
        except OSError as e:
            log(f"window {w.name}: cannot start {w.command[0]!r}: {e}")
            return 127, "failed"
        deadline = t0 + w.timeout_minutes * 60 if w.timeout_minutes else None
        outcome = None
        while True:
            try:
                rc = proc.wait(timeout=1)
                break
            except subprocess.TimeoutExpired:
                pass
            if stop.is_set():
                outcome = "stopped"
            elif deadline and time.monotonic() > deadline:
                outcome = "timeout"
            if outcome:
                _kill_group(proc)
                rc = proc.returncode if proc.returncode is not None else -9
                break
        outcome = outcome or ("ok" if rc == 0 else "failed")
        log(f"window {w.name} end (exit {rc}, {outcome}, {time.monotonic() - t0:.0f}s)")
        return rc, outcome
    finally:
        try:
            settings.active_marker.unlink()
        except FileNotFoundError:
            pass


def tick(settings: Settings, windows: list[Window], now: datetime, state: State,
         stop: threading.Event) -> list[tuple[str, int, str]]:
    """Run whatever is due at `now`. Returns [(window, exit code, outcome)] for windows that ran."""
    background, owner, _ = select(windows, now)
    ran = []
    for w in background + ([owner] if owner else []):
        key = run_key(w, now)
        if state.has(key) or stop.is_set():
            continue
        if w.wait_for_health:
            wait_for_health(settings, stop)
        rc, outcome = run_window(settings, w, stop)
        if outcome != "stopped":           # an interrupted window runs again after restart
            state.add(key)
        ran.append((w.name, rc, outcome))
    return ran


def run_loop(settings: Settings, windows: list[Window], stop: threading.Event) -> None:
    state = State(settings.state_file, settings.history)
    log(f"scheduler started: {len(windows)} window(s), state in {settings.state_dir}")
    paused = False
    while not stop.is_set():
        if settings.maintenance_flag.exists():
            if not paused:
                log(f"MAINTENANCE flag present ({settings.maintenance_flag}): no new windows will start")
                paused = True
            stop.wait(settings.maintenance_poll_seconds)
            continue
        if paused:
            log("MAINTENANCE flag removed: windows resumed")
            paused = False
        try:
            tick(settings, windows, datetime.now(), state, stop)
        except Exception as e:                       # a bug or odd window must not kill the daemon
            log(f"ERROR: tick failed: {e!r}")
        stop.wait(settings.tick_seconds)
    log("scheduler stopped")


# ----------------------------------------------------------------------------- cli

def cmd_check(settings: Settings, windows: list[Window]) -> int:
    probe = dict(os.environ)
    if settings.path:
        probe["PATH"] = settings.path + os.pathsep + probe.get("PATH", "")
    problems = 0
    print(f"state_dir: {settings.state_dir}\nhealth:    {settings.health_url}\n")
    print(f"{'WINDOW':<20}{'KIND':<12}{'WHEN':<42}COMMAND")
    for w in windows:
        when = f"min {w.minutes[0]}-{w.minutes[1] - 1}" + (f", hours {','.join(map(str, w.hours))}" if w.hours else ", every hour")
        when += f", once/{w.every_minutes}m" if w.every_minutes else ", once/hour"
        print(f"{w.name:<20}{('exclusive' if w.exclusive else 'background'):<12}{when:<42}{' '.join(w.command)[:60]}")
        env = {**probe, **{k: _expand(v, probe) for k, v in w.env.items()}}
        if w.cwd and not os.path.isdir(_expand(w.cwd, env)):
            print(f"   WARNING: cwd does not exist: {_expand(w.cwd, env)}"); problems += 1
        exe = _expand(w.command[0], env)
        if "/" in exe:      # a path: relative ones resolve against the window's cwd, like at run time
            base = _expand(w.cwd, env) if w.cwd else os.getcwd()
            found = os.access(os.path.join(base, exe), os.X_OK) and os.path.isfile(os.path.join(base, exe))
        else:
            found = bool(shutil.which(exe, path=env["PATH"]))
        if not found:
            print(f"   WARNING: command not found: {w.command[0]}"); problems += 1
        if w.env_file and not os.path.exists(_expand(w.env_file, env)):
            print(f"   WARNING: env_file not found: {_expand(w.env_file, env)}"); problems += 1
        for k, v in w.env.items():
            if re.search(r"\$\{?\w+", _expand(v, env)):
                print(f"   WARNING: env {k} references an unset variable: {v}"); problems += 1
    return 1 if problems else 0


def cmd_plan(windows: list[Window], at: datetime) -> int:
    background, owner, shadowed = select(windows, at)
    print(f"At {at:%Y-%m-%d %H:%M}:")
    for w in background:
        print(f"  background: {w.name}  (key {run_key(w, at)})")
    if owner:
        print(f"  exclusive:  {owner.name}  (key {run_key(owner, at)})")
        for w in shadowed:
            print(f"  shadowed:   {w.name}  (matches but {owner.name} comes first)")
    else:
        print("  exclusive:  none (idle)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["check", "plan", "tick", "run"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--at", help='plan only: "YYYY-MM-DD HH:MM" (default: now)')
    a = ap.parse_args(argv)
    try:
        settings, windows = load_config(a.config)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    if a.command == "check":
        return cmd_check(settings, windows)
    if a.command == "plan":
        return cmd_plan(windows, datetime.strptime(a.at, "%Y-%m-%d %H:%M") if a.at else datetime.now())
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: stop.set())
    if a.command == "tick":
        state = State(settings.state_file, settings.history)
        res = tick(settings, windows, datetime.now(), state, stop)
        return 1 if any(r[2] in ("failed", "timeout") for r in res) else 0
    run_loop(settings, windows, stop)
    return 0


if __name__ == "__main__":
    sys.exit(main())
