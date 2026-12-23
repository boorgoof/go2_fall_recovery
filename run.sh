#!/usr/bin/env bash
# Runs a Python script with the Isaac Lab environment and this repository on PYTHONPATH.
#   ./run.sh scripts/dump_task.py ...        (a script of this repository)
#   ./run.sh isaaclab:train --task ...       (Isaac Lab's scripts/reinforcement_learning/train.py)
set -euo pipefail
ISAACLAB_PATH="${ISAACLAB_PATH:-$HOME/isaaclab_ws/IsaacLab}"
cd "$(dirname "$0")"
script="$1"; shift
case "$script" in
  isaaclab:train) script="$ISAACLAB_PATH/scripts/reinforcement_learning/train.py" ;;
  isaaclab:play)  script="$ISAACLAB_PATH/scripts/reinforcement_learning/play.py" ;;
esac
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export ISAACLAB_PATH
exec "$ISAACLAB_PATH/.venv/bin/python" "$script" "$@"
