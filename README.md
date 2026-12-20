# glassbox

A language model you can see all the way through: a workbench for looking inside a real LLM and changing anything in it.

- **Backend** (`backend/`, Python + PyTorch, CPU): a from-scratch Llama-style forward pass
  (`backend/lab/model.py`) with a hook at every step, plus the session (context, KV cache,
  interventions, sampler), analysis tools and weight editing. Runs SmolLM2-135M-Instruct in fp32.
- **Frontend** (`frontend/`, React + three.js): only draws. All computation happens on the server.

## Run

    ./run.sh            # builds the UI if needed, serves everything on :8800
    REBUILD=1 ./run.sh  # force a UI rebuild

Open `http://<this-machine>:8800`.
The server listens on all interfaces with no login. Set `LAB_HOST=127.0.0.1` to restrict it.

Other env vars: `LAB_PORT`, `LAB_THREADS` (default 4), `LAB_MODEL` (path to another Llama-architecture model).

## Development

    cd frontend && npm run dev   # Vite on :5173, proxies /api to :8800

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
