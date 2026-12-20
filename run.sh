#!/usr/bin/env bash
# Start glassbox: serves the API and the UI on port 8800 (LAB_PORT to change it).
# Runs ./setup.sh first if anything is missing. REBUILD=1 forces a frontend rebuild.
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ] || [ ! -f models/SmolLM2-135M-Instruct/model.safetensors ] || [ ! -d frontend/dist ] || [ -n "$REBUILD" ]; then
  ./setup.sh
fi
exec .venv/bin/python backend/server.py
