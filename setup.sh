#!/usr/bin/env bash
# glassbox setup: Python env, dependencies, model weights, frontend build.
# Safe to re-run: every step is skipped when it's already done.
#   ./setup.sh          runtime setup
#   ./setup.sh --dev    also installs test dependencies (pytest, httpx)
set -euo pipefail
cd "$(dirname "$0")"

MODEL_ID="HuggingFaceTB/SmolLM2-135M-Instruct"
MODEL_DIR="models/SmolLM2-135M-Instruct"
DEV=0
[ "${1:-}" = "--dev" ] && DEV=1

step() { printf '\n\033[1m==> %s\033[0m\n' "$1"; }
fail() { printf '\n\033[31mError:\033[0m %s\n' "$1" >&2; exit 1; }

# ---------------------------------------------------------------- 1. Python env
step "Python environment (.venv)"
if command -v uv >/dev/null 2>&1; then
  [ -x .venv/bin/python ] || uv venv --python 3.12 .venv
  install() { uv pip install --python .venv/bin/python "$@"; }
else
  if [ ! -x .venv/bin/python ]; then
    PY=$(command -v python3 || true)
    [ -n "$PY" ] || fail "python3 not found. Install Python 3.10+ or uv (https://docs.astral.sh/uv/)."
    "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 10))' \
      || fail "Python 3.10+ is required (found $("$PY" --version 2>&1)). Install a newer Python, or uv, which fetches one for you."
    "$PY" -m venv .venv 2>/dev/null || {
      rm -rf .venv
      fail "Could not create a virtual env. On Debian/Ubuntu: sudo apt install python3-venv. Or install uv: curl -LsSf https://astral.sh/uv/install.sh | sh"
    }
    .venv/bin/python -m pip install --quiet --upgrade pip
  fi
  install() { .venv/bin/python -m pip install --quiet "$@"; }
fi
echo "using $(.venv/bin/python --version)"

# ---------------------------------------------------------------- 2. PyTorch
step "PyTorch"
if .venv/bin/python -c 'import torch' 2>/dev/null; then
  echo "already installed: torch $(.venv/bin/python -c 'import torch; print(torch.__version__)')"
elif [ "$(uname -s)" = "Linux" ]; then
  install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only build, ~200 MB instead of ~2 GB
else
  install torch
fi

# ---------------------------------------------------------------- 3. Dependencies
step "Python dependencies"
if [ "$DEV" = 1 ]; then install -r backend/requirements-dev.txt; else install -r backend/requirements.txt; fi

# ---------------------------------------------------------------- 4. Model
step "Model weights ($MODEL_ID, ~270 MB)"
if [ -f "$MODEL_DIR/model.safetensors" ] && [ -f "$MODEL_DIR/tokenizer.json" ]; then
  echo "already downloaded: $MODEL_DIR"
else
  .venv/bin/python - "$MODEL_ID" "$MODEL_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, out = sys.argv[1], sys.argv[2]
snapshot_download(repo, local_dir=out, allow_patterns=["*.json", "*.safetensors", "*.txt"])
print("saved to", out)
PY
fi

# ---------------------------------------------------------------- 5. Frontend
step "Frontend build"
FRONTEND_FRESH=0
if [ -d frontend/dist ] && .venv/bin/python scripts/frontend_build_stamp.py --check >/dev/null 2>&1; then
  FRONTEND_FRESH=1
fi
if [ "$FRONTEND_FRESH" = 1 ] && [ -z "${REBUILD:-}" ]; then
  echo "already built from current sources (REBUILD=1 ./setup.sh to rebuild)"
else
  command -v node >/dev/null 2>&1 || fail "Node.js not found. Install Node 20.19+ or 22.12+ (https://nodejs.org), then re-run ./setup.sh."
  node -e 'const [a,b]=process.versions.node.split(".").map(Number); process.exit((a===20&&b>=19)||(a===22&&b>=12)||a>22?0:1)' \
    || fail "Node $(node --version) is too old for Vite. Install Node 20.19+ or 22.12+."
  if [ ! -x frontend/node_modules/.bin/vite ] || [ ! -f frontend/node_modules/.package-lock.json ] \
      || [ frontend/package-lock.json -nt frontend/node_modules/.package-lock.json ]; then
    (cd frontend && npm ci --no-audit --no-fund --loglevel=error)
  fi
  (cd frontend && ./node_modules/.bin/vite build --logLevel warn)
  .venv/bin/python scripts/frontend_build_stamp.py --write
fi

# ---------------------------------------------------------------- 6. Check
step "Checking everything loads"
.venv/bin/python - "$MODEL_DIR" "$PWD/backend" <<'PY'
import importlib, json, pkgutil, sys
from pathlib import Path
import torch, fastapi, uvicorn, numpy, tokenizers, safetensors  # noqa: F401
from tokenizers import Tokenizer
d, backend = sys.argv[1], Path(sys.argv[2])
cfg = json.load(open(f"{d}/config.json"))
tok = Tokenizer.from_file(f"{d}/tokenizer.json")
assert tok.get_vocab_size() == cfg["vocab_size"], "tokenizer and model config disagree"
sys.path.insert(0, str(backend))
import lab
for mod in sorted(m.name for m in pkgutil.iter_modules(lab.__path__)):
    importlib.import_module("lab." + mod)
for path in [backend / "server.py", *sorted((backend / "lab").glob("*.py"))]:
    compile(path.read_text(encoding="utf-8"), str(path), "exec")
print(f"torch {torch.__version__} · {cfg['num_hidden_layers']} layers · vocab {cfg['vocab_size']} · backend modules import")
PY

printf '\n\033[32mReady.\033[0m Start it with ./run.sh, then open http://localhost:8800\n'
