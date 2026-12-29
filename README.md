# Glassbox

**See inside a real language model — and change anything while it thinks.**

Most LLM explainers rely on static diagrams and hand-wavy analogies. **Glassbox** runs a real transformer on your CPU through a from-scratch PyTorch forward pass with a hook at every single operation — so you can follow a live prediction step by step, inspect every tensor in 2D and 3D, edit activations or weights mid-flight, and watch the output change immediately.

No GPU. No API keys. One command to run locally.

---

## Why Glassbox?

- **Real numbers, never cartoons.** Every token probability, attention weight, neuron spike, KV-cache slot, and gradient is computed live in Python/PyTorch on a real model (`SmolLM2-135M-Instruct` out of the box, plus local Llama and GPT-2 checkpoints or custom tiny models you build from scratch).
- **Accessible on step one, bottomless when you dig.** Open the app to a plain-English, step-by-step walkthrough of a single prediction — then click straight into deep mechanistic interpretability, live model surgery, sampling sandboxes, and training workbenches.
- **Interactive 2D & 3D visuals.** Explore 3D embedding neighborhoods, residual-stream skylines, attention patterns, MLP activations, and KV caches — with full 2D/table fallbacks when WebGL is unavailable.
- **Private & local-first.** Runs on your laptop CPU (`~1.5 GB` disk, `~2 GB` RAM). Each browser tab gets its own isolated model copy, cache, and experiment state.

---

## What You Can Do

### 1. Walk through a prediction, step by step (`Flow`)
Start at **Flow** (`#flow`) for an unbroken, newcomer-friendly tour of how an LLM predicts the next word — using your own prompt and live numbers from the server:
- **Text into numbers:** chat templates, BPE tokenization, token IDs, and 3D embedding space.
- **Attention built from scratch:** queries, keys, values, rotary positions (or learned positions on GPT-2), causal masking, softmax shares, and multi-head mixing.
- **Thinking & depth:** MLP expansion, activation gates, residual additions, and stepping through all 30 layers.
- **Choosing the next word:** final normalization, unembedding dot products, temperature/top-k/top-p sampling, KV caching, and stopping.

Every step explains **why it's needed**, **what happens**, and hides **the exact numbers** behind a one-click fold. Jump anytime to **Glass** (`#flow/glass`), the **Transformer Map** (`#flow/transformer`), or click **Everything about … ›** on any step to open that part's full deep-dive and return right where you left off.

### 2. Perform live model surgery
Don't just read about how transformers behave — break them and see what happens:
- **Attention:** zero, scale, or force individual heads; change attention temperature; inspect head roles (previous-token, sink, induction).
- **MLP & Residual stream:** clamp or scale specific neurons; inject contrastive or activation-derived steering vectors; watch predictions evolve layer by layer with the logit lens.
- **KV Cache:** inspect per-slot keys and values, evict or corrupt cached memory, copy slots, and compare stale vs. fresh caches.
- **Architecture & Weights:** edit weights directly, quantize or prune tensors, tweak RoPE scaling, disable the causal mask, swap activation functions, or skip, repeat, and reorder layers.

### 3. Explore modern LLM systems hands-on
- **Sampling & decoding:** trace every stage of the sampler pipeline, build beam trees, step through **speculative decoding** (draft/verify/rollback), and test **constrained JSON-schema & tool-call decoding** byte by byte.
- **Interpretability & experiments:** run activation patching, input attribution, sparse autoencoders & linear probes, local document RAG retrieval with source-to-attention links, and a tiny end-to-end vision-language patch tracer.
- **Build & train tiny models:** assemble scratch Llama, GPT-2, or MoE micro-models, run gradient descent on your own text, and watch loss and weights update in real time.
- **17 Guided Tours & Learn hub:** interactive lessons that follow you across tabs with live computed checks and one-key baseline restore (`Esc`).

---

## Quick Start

```bash
git clone https://github.com/ankojh/glassbox.git
cd glassbox
./run.sh
```

Then open **http://localhost:8800**.

On first launch, `./run.sh` automatically sets up the Python virtual environment, installs CPU-only PyTorch, downloads `SmolLM2-135M-Instruct` (~260 MB), and builds the frontend. Subsequent launches start straight away (and automatically rebuild the UI if you edit frontend code).

### Requirements
- **OS:** Linux or macOS (runs on CPU — no GPU required)
- **Python:** [uv](https://docs.astral.sh/uv/) (recommended) or Python 3.10+ with `venv`
- **Node.js:** 20.19+ or 22.12+ (for building the UI)
- **Resources:** ~1.5 GB disk, ~2 GB free RAM

---

## Inside the Workbench

| Tab | What you can explore & change |
| :--- | :--- |
| **Flow** | Guided 46-step walkthrough (`#flow`), compact Glass view (`#flow/glass`), Transformer Map, and full part pages (`#flow/a-z`) |
| **Overview** | Live architecture summary, parameter breakdown, local model picker, and 3D activation skyline |
| **Tokens** | Step-by-step BPE merges, vocabulary explorer, chat templates, custom positions, and masking |
| **Embeddings** | 3D embedding space, nearest neighbors, vector arithmetic, soft tokens, and row swaps |
| **Attention** | Per-head patterns, head atlas, RoPE frequencies, head ablation, and attention forcing |
| **MLP** | Top activating neurons, sparsity, promoted tokens, neuron clamping, and steering |
| **Residual** | Logit lens, direct logit attribution, layer norms, 3D token trajectories, and steering vectors |
| **KV Cache** | 3D cache view, stale-vs-fresh diffs, eviction, scaling, slot copying, and memory implantation |
| **Sampling** | Full sampler chain, beam search, speculative decoding, and constrained JSON / tool-call masks |
| **Weights** | Weight heatmaps, histograms, singular values, pruning, quantization, low-rank edits, and diffs |
| **Surgery** | Live architectural controls: RoPE base/scale, norms, causal mask, activations, and layer ordering |
| **Training** | Live gradient descent on any text and parameter subset, loss curves, and scratch model builder |
| **Experiments** | Activation patching, sparse autoencoders & probes, local RAG retrieval, vision-language trace, and runtime profiling |
| **Learn** | 17 interactive guided tours, searchable equations with live substitutions, and a 190+ term glossary |

---

## Architecture

- **Backend (`backend/`, Python + PyTorch):** From-scratch transformer forward passes (`backend/lab/model.py`, `backend/lab/gpt2.py`) with hooks at every layer and sub-step, isolated per-tab workspaces, analysis endpoints, and weight editing.
- **Frontend (`frontend/`, React + Three.js):** Pure visualization and interactive controls — all math stays authoritative on the server.

### Development

```bash
cd frontend && npm run dev                   # Vite dev server on :5173 (proxies /api -> :8800)
./setup.sh --dev && .venv/bin/python -m pytest backend/tests
cd frontend && npx tsc --noEmit
node --test frontend/tests/*.test.mjs
```

---

## Technical Reference

Looking for environment variables (`LAB_*`), workspace/owner persistence rules, local model registry & GPT-2 adapter contracts, full API route specs, verification suites, or troubleshooting?

See **[docs/technical-reference.md](docs/technical-reference.md)**.
