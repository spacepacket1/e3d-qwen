#!/usr/bin/env bash
# e3d-qwen installer for macOS on Apple Silicon.
#
# DRY RUN BY DEFAULT: shows what it would do and renders the launchd files to a preview folder.
# Nothing is written, installed or loaded until you pass --apply.
#
#   ./install.sh                      preview
#   ./install.sh --apply              create the venv, render + install launchd agents, load them
#   ./install.sh --apply --no-load    install the files but do not start anything
#
# Options: --home DIR  --python PATH  --config FILE  --prefix LABEL_PREFIX  --port N  --host ADDR
#          --model HF_ID  --launch-agents-dir DIR  --skip-venv  --no-load  --force  -h
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APPLY=0; NO_LOAD=0; SKIP_VENV=0; FORCE=0
HOME_DIR="$HERE"; PY=""; CONFIG=""; AGENTS_DIR="$HOME/Library/LaunchAgents"
PREFIX="ai.e3d.qwen"; PORT=5050; HOST="127.0.0.1"; MODEL="mlx-community/Qwen2.5-7B-Instruct-4bit"
CHILD_PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"

say()  { printf '%s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
die()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
doit() { if (( APPLY )); then "$@"; else say "  would run: $*"; fi; }

while (( $# )); do
  case "$1" in
    --apply) APPLY=1;; --no-load) NO_LOAD=1;; --skip-venv) SKIP_VENV=1;; --force) FORCE=1;;
    --home) HOME_DIR="$2"; shift;; --python) PY="$2"; shift;; --config) CONFIG="$2"; shift;;
    --prefix) PREFIX="$2"; shift;; --port) PORT="$2"; shift;; --host) HOST="$2"; shift;;
    --model) MODEL="$2"; shift;; --launch-agents-dir) AGENTS_DIR="$2"; shift;;
    -h|--help) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 0;;
    *) die "unknown option: $1 (try --help)";;
  esac
  shift
done

HOME_DIR="$(cd "$HOME_DIR" && pwd)"
CONFIG="${CONFIG:-$HOME_DIR/scheduler/windows.toml}"
LOGS="$HOME_DIR/logs"
LABEL_SERVER="$PREFIX-server"; LABEL_SCHEDULER="$PREFIX-scheduler"
UIDN="$(id -u)"
PROBLEMS=0
problem() { warn "$*"; PROBLEMS=$((PROBLEMS + 1)); }

say "e3d-qwen install ($([[ $APPLY == 1 ]] && echo APPLY || echo 'DRY RUN'))"
say "  home:   $HOME_DIR"
say "  agents: $AGENTS_DIR  (labels: $LABEL_SERVER, $LABEL_SCHEDULER)"
say "  server: http://$HOST:$PORT  model: $MODEL"
say ""

# --- 1. platform ----------------------------------------------------------------------------------
[[ "$(uname -s)" == "Darwin" ]] || problem "this installer is for macOS (launchd); found $(uname -s)"
[[ "$(uname -m)" == "arm64" ]]  || problem "MLX needs Apple Silicon; found $(uname -m)"

# --- 2. python >= 3.11 -----------------------------------------------------------------------------
pick_python() {
  local c
  # Prefer the versions mlx-lm is tested on; the unversioned python3 may be newer than MLX has wheels for.
  for c in "$PY" /opt/homebrew/bin/python3.14 /opt/homebrew/bin/python3.13 /opt/homebrew/bin/python3.12 \
           /opt/homebrew/bin/python3.11 /usr/local/bin/python3.14 /usr/local/bin/python3.13 \
           /usr/local/bin/python3.12 /usr/local/bin/python3.11 "$(command -v python3 || true)"; do
    [[ -n "$c" && -x "$c" ]] || continue
    if "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
      printf '%s' "$c"; return 0
    fi
  done
  return 1
}
if PYBIN="$(pick_python)"; then
  say "python: $PYBIN ($("$PYBIN" --version 2>&1))"
  "$PYBIN" -c 'import sys; sys.exit(0 if sys.version_info < (3, 15) else 1)' || warn "Python >= 3.15 is untested with mlx-lm 0.30.5; if pip fails, install python@3.14 and pass --python"
else PYBIN=""; problem "no Python >= 3.11 found (brew install python, or pass --python PATH)"; fi

# --- 3. conflicts with a server or scheduler that is already running ----------------------------
loaded() { launchctl print "gui/$UIDN/$1" >/dev/null 2>&1; }
if ! loaded "$LABEL_SERVER"; then
  holder="$(lsof -iTCP:"$PORT" -sTCP:LISTEN -nP -t 2>/dev/null | head -1 || true)"
  [[ -z "$holder" ]] || problem "port $PORT is already in use (pid $holder); stop that server or pass --port"
fi
for old in com.e3d.llm.gunicorn ai.e3d.qwen-adapter-window-runner; do
  if loaded "$old"; then
    problem "older e3d agent '$old' is loaded; stop it first (launchctl bootout gui/$UIDN/$old) or two schedulers will fight over the GPU"
  fi
done
if (( PROBLEMS )) && (( APPLY )) && (( ! FORCE )); then
  die "fix the problems above, or re-run with --force if you know they are fine"
fi

# --- 4. render the launchd files to a preview folder and lint them --------------------------------
PREVIEW="$(mktemp -d "${TMPDIR:-/tmp}/e3d-qwen-launchd.XXXXXX")"
xml()  { printf '%s' "$1" | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g'; }
subst(){ printf '%s' "$(xml "$1")" | sed -e 's/[\\&|]/\\&/g'; }
render() {
  sed -e "s|{{E3D_QWEN_HOME}}|$(subst "$HOME_DIR")|g" -e "s|{{PYTHON}}|$(subst "${PYBIN:-python3}")|g" \
      -e "s|{{LABEL_SERVER}}|$(subst "$LABEL_SERVER")|g" -e "s|{{LABEL_SCHEDULER}}|$(subst "$LABEL_SCHEDULER")|g" \
      -e "s|{{CONFIG}}|$(subst "$CONFIG")|g" -e "s|{{LOGS}}|$(subst "$LOGS")|g" -e "s|{{PATH}}|$(subst "$CHILD_PATH")|g" \
      -e "s|{{PORT}}|$(subst "$PORT")|g" -e "s|{{HOST}}|$(subst "$HOST")|g" -e "s|{{MODEL}}|$(subst "$MODEL")|g" "$1" > "$2"
  if grep -q '{{' "$2"; then die "unrendered placeholder left in $2"; fi
  if command -v plutil >/dev/null 2>&1; then plutil -lint "$2" >/dev/null || die "rendered plist is invalid: $2"; fi
}
render "$HERE/launchd/server.plist.template"    "$PREVIEW/$LABEL_SERVER.plist"
render "$HERE/launchd/scheduler.plist.template" "$PREVIEW/$LABEL_SCHEDULER.plist"
say "rendered + linted launchd files in $PREVIEW"

# --- 5. directories, venv, scheduler config --------------------------------------------------------
say ""; say "steps:"
for d in state logs adapters; do say "  dir:  $HOME_DIR/$d"; doit mkdir -p "$HOME_DIR/$d"; done

if (( SKIP_VENV )); then say "  venv: skipped (--skip-venv)"
elif [[ -x "$HOME_DIR/.venv/bin/python3" ]]; then say "  venv: exists ($HOME_DIR/.venv)"
else
  say "  venv: create $HOME_DIR/.venv and install requirements.txt (downloads mlx-lm; the model itself downloads on first start)"
  [[ -n "$PYBIN" ]] && doit "$PYBIN" -m venv "$HOME_DIR/.venv"
  doit "$HOME_DIR/.venv/bin/pip" install --quiet --upgrade pip
  doit "$HOME_DIR/.venv/bin/pip" install --quiet -r "$HOME_DIR/requirements.txt"
fi

if [[ -f "$CONFIG" ]]; then say "  config: $CONFIG (kept as is)"
else
  say "  config: copy scheduler/windows.example.toml -> $CONFIG (edit it for your harnesses)"
  doit cp "$HERE/scheduler/windows.example.toml" "$CONFIG"
fi
if [[ -n "$PYBIN" ]]; then
  say ""; say "config check:"
  chk="$CONFIG"; [[ -f "$chk" ]] || chk="$HERE/scheduler/windows.example.toml"
  E3D_QWEN_HOME="$HOME_DIR" "$PYBIN" "$HERE/scheduler/e3d_qwen_scheduler.py" check --config "$chk" | sed 's/^/  /' \
    || say "  (warnings above are about paths on THIS machine; fix them in windows.toml before relying on a window)"
fi

# --- 6. install and load the agents ----------------------------------------------------------------
say ""
install_agent() {
  local label="$1" src="$PREVIEW/$1.plist" dst="$AGENTS_DIR/$1.plist"
  if (( APPLY )); then
    mkdir -p "$AGENTS_DIR"
    if [[ -f "$dst" ]] && cmp -s "$src" "$dst"; then say "  $label: plist unchanged"
    else
      [[ -f "$dst" ]] && { cp "$dst" "$dst.bak-$(date +%Y%m%d%H%M%S)"; say "  $label: existing plist backed up"; }
      cp "$src" "$dst"; say "  $label: plist written to $dst"
    fi
  else
    say "  would install $dst"
  fi
  if (( ! NO_LOAD )); then
    if (( APPLY )); then
      loaded "$label" && launchctl bootout "gui/$UIDN/$label" 2>/dev/null || true
      launchctl bootstrap "gui/$UIDN" "$dst"; say "  $label: loaded"
    else say "  would load $label"; fi
  fi
}
install_agent "$LABEL_SERVER"
install_agent "$LABEL_SCHEDULER"

say ""
if (( APPLY )); then
  say "Installed."
  (( NO_LOAD )) || say "Check the server (first start downloads the model, so allow a few minutes):
  curl -s http://$HOST:$PORT/health
  tail -f $LOGS/server.err.log $LOGS/scheduler.log"
  say "Headless Mac: LaunchAgents only start after a login. See docs/install.md (automatic login, sleep settings)."
else
  say "Dry run only; nothing was changed. Re-run with --apply to install."
  (( PROBLEMS )) && say "($PROBLEMS problem(s) above would block --apply unless you pass --force.)"
fi
exit 0
