#!/usr/bin/env bash
# Stop and remove the e3d-qwen launchd agents. Leaves the venv, state, logs and adapters alone.
#   ./uninstall.sh [--prefix ai.e3d.qwen] [--launch-agents-dir DIR]
set -euo pipefail
PREFIX="ai.e3d.qwen"; AGENTS_DIR="$HOME/Library/LaunchAgents"
while (( $# )); do
  case "$1" in
    --prefix) PREFIX="$2"; shift;; --launch-agents-dir) AGENTS_DIR="$2"; shift;;
    -h|--help) sed -n '2,3p' "$0" | sed 's/^# \{0,1\}//'; exit 0;;
    *) echo "unknown option: $1" >&2; exit 1;;
  esac; shift
done
UIDN="$(id -u)"
for label in "$PREFIX-scheduler" "$PREFIX-server"; do      # scheduler first, so nothing is mid-window
  if launchctl print "gui/$UIDN/$label" >/dev/null 2>&1; then
    launchctl bootout "gui/$UIDN/$label" && echo "stopped $label"
  fi
  if [[ -f "$AGENTS_DIR/$label.plist" ]]; then rm "$AGENTS_DIR/$label.plist" && echo "removed $AGENTS_DIR/$label.plist"; fi
done
echo "Left in place: .venv, state/, logs/, adapters/ (delete them yourself if you want them gone)."
