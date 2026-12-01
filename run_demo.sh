#!/bin/bash
# Runs the demo limited to 2 CPU cores and 2 GB RAM (cgroup). Falls back to taskset if systemd-run is unavailable.
. .venv/bin/activate 2>/dev/null
PY=$(which python3)
if sudo -n true 2>/dev/null && command -v systemd-run >/dev/null; then
  exec sudo systemd-run --scope --quiet -p MemoryMax=2G -p MemorySwapMax=0 -p AllowedCPUs=0-1 --uid=$(id -u) --gid=$(id -g) --setenv=HOME=$HOME "$PY" demo.py --model model.gguf "$@"
else
  exec taskset -c 0,1 "$PY" demo.py --model model.gguf "$@"
fi
