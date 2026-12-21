#!/usr/bin/env bash
# Start glassbox: serves the API and the UI on loopback port 8800 (LAB_PORT to change it).
# Private workspaces are loopback-only by default; for a trusted LAN opt in explicitly:
#   LAB_ALLOW_LAN=1 LAB_HOST=0.0.0.0 ./run.sh
# Runs ./setup.sh first if anything is missing or the UI build is stale. REBUILD=1 forces a frontend rebuild.
set -e
cd "$(dirname "$0")"
need_setup=0
if [ ! -x .venv/bin/python ] || [ ! -f models/SmolLM2-135M-Instruct/model.safetensors ] || [ ! -d frontend/dist ] || [ -n "$REBUILD" ]; then
  need_setup=1
elif ! .venv/bin/python scripts/frontend_build_stamp.py --check >/dev/null 2>&1; then
  need_setup=1
fi
if [ "$need_setup" = 1 ]; then
  ./setup.sh
fi
exec .venv/bin/python backend/server.py
