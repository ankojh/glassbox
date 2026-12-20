# glassbox

A language model you can see all the way through: a workbench for looking inside a real LLM and changing anything in it.

- **Backend** (`backend/`, Python + PyTorch, CPU): a from-scratch Llama-style forward pass
  (`backend/lab/model.py`) with a hook at every step, plus the session (context, KV cache,
  interventions, sampler), analysis tools and weight editing. Runs SmolLM2-135M-Instruct in fp32.
- **Frontend** (`frontend/`, React + three.js): only draws. All computation happens on the server.

## Quick start

    git clone https://github.com/ankojh/glassbox.git
    cd glassbox
    ./setup.sh     # one time: Python env, dependencies, model, UI build
    ./run.sh       # then open http://localhost:8800

`./run.sh` also runs the setup by itself if anything is missing, so on a fresh machine it is the only command you need.

### Requirements

- **Linux** (tested on Debian) **or macOS** (should work, not yet tested). It runs on the CPU, so no GPU is needed. A 2012 quad-core Intel i7 Mac mini generates about 10–15 tokens per second.
- **[uv](https://docs.astral.sh/uv/)** (recommended), or **Python 3.10+** with the `venv` module. On Debian or Ubuntu that means `sudo apt install python3-venv`. With uv, setup fetches Python 3.12 for you.
- **Node.js 20.19+ or 22.12+** to build the UI.
- About **1.5 GB of disk** and **2 GB of free RAM**.

### What `setup.sh` does

Every step is skipped when it's already done, so re-running it is safe.

1. Creates `.venv/` (with uv if it's installed, otherwise `python3 -m venv`).
2. Installs PyTorch. On Linux it uses the CPU-only build: about 200 MB instead of about 2 GB.
3. Installs `backend/requirements.txt`. Use `./setup.sh --dev` to add the test tools.
4. Downloads [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) (about 270 MB) into `models/`.
5. Builds the UI into `frontend/dist/`.
6. Checks that everything loads.

### Running

    ./run.sh                  # serves the API and the UI on :8800
    REBUILD=1 ./run.sh        # rebuild the UI first (after changing frontend code)
    LAB_PORT=9000 ./run.sh    # another port

The server listens on all network interfaces, with no login, so other devices on your network can open it at `http://<this-machine>:8800`. Use `LAB_HOST=127.0.0.1 ./run.sh` to keep it to this machine only.

Other settings: `LAB_THREADS` (CPU threads, default 4) and `LAB_MODEL` (path to another Llama-architecture model folder).

## Development

    cd frontend && npm run dev                         # Vite on :5173, proxies /api to :8800
    ./setup.sh --dev && .venv/bin/python -m pytest backend/tests
    node scripts/check_glossary.mjs                   # every <Info term> has a glossary entry

## Guided tour

The **Guided tour** button (top right) opens 10 hands-on lessons, about 55 minutes in all: sampling, temperature,
tokens and templates, attention heads, induction heads, the logit lens, steering, KV-cache memory,
activation patching, and breaking then retraining the weights. A lesson card follows you across tabs. Its
buttons can set each experiment up for you, and steps tick themselves off when the lab reaches the right state.
Lessons live in `frontend/src/tour/lessons.tsx`, and each step is plain data (text, optional action, optional check).

## What's exposed

| Tab | You can see | You can change |
|---|---|---|
| Overview | architecture, parameter counts, 3D activation skyline | — |
| Tokens | tokenizer, BPE merges step by step, vocabulary, chat template | template, positions, attention masking, insert by id |
| Embeddings | 3D embedding space, neighbours, vector arithmetic | soft tokens, swap embedding rows, embedding noise |
| Attention | every head's pattern, head atlas (prev/sink/induction/entropy), RoPE frequency contributions | ablate heads (zero/mean/scale), attention temperature, block or force attention |
| MLP | top neurons, sparsity, what each neuron promotes | clamp/zero/scale neurons, neuron steering vectors |
| Residual | logit lens, direct logit attribution, norms, 3D token trajectories | steering vectors (contrastive, random, from activations) |
| KV cache | 3D cache, per-slot K/V vectors, stale-vs-fresh diff, hit/miss counters | stale-cache policy, evict, mask, scale, noise, copy slots, implant memories |
| Sampling | every sampler stage, the random draw, history, beam tree, many samples | temperature, top-k/p, min-p, typical, penalties, n-gram, XTC, mirostat, seed, chain order, logit bias, manual token choice |
| Weights | heatmaps, histograms, singular values, diffs | set values, noise, scale, prune, quantize, low-rank, shuffle, reset |
| Surgery | — | RoPE base/scale, norms, ε, attention scale, causal mask, activation fn, layer order (skip/repeat/reorder) |
| Training | loss curve, gradient size, per-token loss before/after | gradient descent on any text, any parameter subset |
| Experiments | with/without comparison, activation patching, input attribution | — |
| Learn | 46 concepts, each linked to where it lives | — |
