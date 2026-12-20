#!/usr/bin/env bash
# Start LLM Lab: builds the frontend if needed, then serves API + UI on port 8800.
set -e
cd "$(dirname "$0")"
if [ ! -d frontend/dist ] || [ -n "$REBUILD" ]; then
  (cd frontend && npm install --silent && npx vite build)
fi
exec .venv/bin/python backend/server.py
