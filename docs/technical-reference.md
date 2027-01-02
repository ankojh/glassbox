# Glassbox Technical Reference

> New here? Start with the [README](../README.md): setup, a first exercise, and what each page is for.

Glassbox is a workbench for looking inside a real language model and changing anything in it.

- **Backend** (`backend/`, Python + PyTorch, CPU): a from-scratch Llama-style forward pass
  (`backend/lab/model.py`) with a hook at every step, plus the session (context, KV cache,
  interventions, sampler), analysis tools and weight editing. Runs SmolLM2-135M-Instruct in fp32.
- **Frontend** (`frontend/`, React + three.js): draws what the server sends. The model's calculations happen on
  the server. The one exception is a quick sampler estimate in Flow, labelled “Approximate preview”, which is
  replaced by the server's numbers.

**Contents:** [Quick start](#quick-start) · [Running and storage](#running) · [Model families and tool limits](#model-families-and-tool-limits) · [Development](#development) · [Flow](#flow-step-by-step-path) · [What each page shows and changes](#what-each-page-shows-and-changes) · [Guided tour and lessons](#guided-tour-and-lessons) · [Speculative decoding](#speculative-decoding) · [Constrained decoding](#constrained-decoding-and-local-mock-tool-exchange) · [Retrieval](#local-document-retrieval-and-promptcontext-experiments) · [Image to tokens](#tiny-local-vision-language-adapter) · [Memory, precision and speed](#runtime-measurement-cost-charts-and-precision) · [Virtual ranks and batching](#two-virtual-ranks-and-continuous-decode-batching) · [Sparse features](#sparse-features-and-linear-probes) · [Limits and defaults](#key-resource-limits-and-defaults) · [Troubleshooting](#troubleshooting)

Commands on this page run from the repository root.

## Quick start

    git clone https://github.com/ankojh/glassbox.git
    cd glassbox
    ./setup.sh     # one time: Python env, dependencies, model, UI build
    ./run.sh       # then open http://localhost:8800

`./run.sh` also runs `./setup.sh` by itself if anything is missing or the UI build is stale, so on a fresh machine it is the only command you need. On an existing checkout (including a v1 install with an old `frontend/dist`) `./run.sh` rebuilds the UI from the current sources before serving it.

### Upgrading an existing installation

`./run.sh` and `./setup.sh` validate the UI build before anything is served. `scripts/frontend_build_stamp.py` hashes the frontend build inputs (`frontend/src/**`, `index.html`, `package.json`, `package-lock.json`, `vite.config.ts`, `tsconfig*.json`) into `frontend/dist/.build-stamp`. A missing stamp (every pre-existing v1 `frontend/dist`), or changed inputs, triggers a new `vite build`; `npm ci` runs first only when `node_modules` is missing or older than the lockfile. A repeated launch reuses the matching build.

    ./setup.sh                 # check/install env, deps, model, current UI and backend imports
    ./run.sh                   # same checks, then start http://127.0.0.1:8800
    REBUILD=1 ./run.sh         # force a UI rebuild (or REBUILD=1 ./setup.sh)
    .venv/bin/python scripts/frontend_build_stamp.py --check   # print ok or the stale reason

Existing `.venv/`, `models/`, `workspace-data/` owner saves/files and `notebook-data/` legacy records are preserved. v2 adds no Python packages beyond the v1 `backend/requirements.txt`; setup’s final check imports every backend module and compiles every backend `.py` file.

### Requirements

- **Linux** (tested on Debian) **or macOS** (should work, not yet tested). It runs on the CPU, so no GPU is needed. Measured v1 end-to-end generation on the verification machine (`LAB_THREADS=4`, full sampler diagnostics) is about 5 tokens/s. That is one older laptop, not a promise for yours; see [measured limits](#measured-limits-and-verification-evidence).
- **[uv](https://docs.astral.sh/uv/)** (recommended), or **Python 3.12+** with the `venv` module. On Debian or Ubuntu that means `sudo apt install python3-venv`. With uv, setup finds or fetches Python 3.12 for you. Without uv, `setup.sh` itself only checks for 3.10, but the pinned NumPy release needs 3.12, so an older Python stops at the dependency step.
- **Node.js 20.19+ or 22.12+** to build the UI. It must be on `PATH` as `node` (with its `npm`) whenever `./setup.sh`/`./run.sh` rebuilds the UI. If Node is installed through nvm in a non-login shell, load it first (for example `source "$HOME/.nvm/nvm.sh" && nvm use 26.15.1`) or prepend its bin directory (`export PATH="$HOME/.nvm/versions/node/v26.15.1/bin:$PATH"`). The build-stamp helper itself only needs `.venv/bin/python`.
- About **1.6 GB of disk** and **2 GB of free RAM** for one browser tab. Each open tab keeps its own copy of the model.

### What `setup.sh` does

Every step is skipped when it's already done, so re-running it is safe.

1. Creates `.venv/` (with uv if it's installed, otherwise `python3 -m venv`).
2. Installs PyTorch. On Linux it uses the CPU-only build: about 200 MB instead of about 2 GB.
3. Installs `backend/requirements.txt`. Use `./setup.sh --dev` to add the test tools.
4. Downloads [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) (about 270 MB) into `models/`.
5. Builds the UI into `frontend/dist/` when the directory is missing or its source stamp is stale (see upgrading above), using `frontend/node_modules/.bin/vite`.
6. Checks that runtime imports, all backend modules and Python syntax load, and that the tokenizer matches the model config.

### Running

    ./run.sh                  # serves the API and the UI on http://127.0.0.1:8800
    REBUILD=1 ./run.sh        # rebuild the UI first (after changing frontend code)
    REBUILD=1 ./setup.sh      # rebuild the UI without starting the server
    LAB_PORT=9000 ./run.sh    # another port
    LAB_DIST=/tmp/ui ./run.sh # serve an alternate prebuilt UI directory (frontend/dist is still kept up to date)

Private workflows default to **loopback only** (`127.0.0.1`). Private reads and mutations require same-origin authorization and CORS is not opened with a wildcard. State is split into two scopes:

- **Live tab runtime** (temporary) — each browser tab gets an opaque `X-Lab-Workspace` token (plus a cookie fallback for v1/curl) owning its own model copy, tokenizer, session/KV cache, edits, training, controls and in-flight jobs. Idle expiry (`LAB_WORKSPACE_TTL`, default 1 hour) releases that live model/cache/controls/jobs from memory; the next request rebuilds a fresh runtime. Until something writes to them, the weights are the same memory for every tab that uses the same checkpoint (`backend/lab/memory.py`); the kernel copies a 4 KiB page for a tab at its first write, so an edit never reaches another tab. Freed memory is returned to the system by a thread of its own after a workspace closes or a model is swapped or unloaded. A new tab or unrelated client never sees another tab's live prompt, cache or weight changes. Each workspace can also swap to another compatible local checkpoint, cancel a pending load, or unload the live model from the **Local model registry** picker in Overview/Surgery. Swaps build a fresh runtime off to the side and activate it atomically at `model_revision + 1`; failures/cancellation keep the active revision intact. Traces, breakpoints, debug history, requested headers (`X-Lab-Model-Revision`), tours and background jobs are scoped to that model revision, and the last selection/unload state is persisted in the workspace's private store (durable records/files are never removed by swap/unload/expiry).
- **Persistent saves** — deliberate saves (notebook records), local files, corpora, tokenizers, checkpoints, adapters and built models live on disk under `workspace-data/owners/` (or `LAB_WORKSPACE_DIR/owners/`). Reaching them takes two keys:
  - The **owner capability**, an opaque value kept only in an HttpOnly `SameSite=Strict` cookie. It is never placed in URLs, response bodies or logs. Unrelated clients get their own owner store and cannot access yours. Clearing browser cookies loses access to that store (the data remains on disk until explicitly deleted).
  - The **workspace** the save was made in. Inside the owner store each workspace has its own folder. The interface keeps the workspace token in the tab's `sessionStorage`, so the same tab finds its saves again after a reload, an idle expiry or a server restart. **A new tab opens a new workspace and does not list saves made in another tab**, even in the same browser. Closing a tab does not delete its saves, but the interface has no way to open them from a different tab. Export or download what you want to use elsewhere.

  Notebook records persist until explicitly deleted; sweeps remain live per-tab jobs. Files keep the exact `expires_at` lifetime they were given (default `LAB_FILE_TTL_SECONDS`; `ttl_seconds: null` / “Keep” means forever) — idle runtime expiry never shortens it. Files also have explicit download/export/delete controls, opaque IDs, bounded uploads and atomic writes.

API clients can send a workspace token in `X-Lab-Workspace`, or keep the cookies and stay in the same workspace. A request with neither opens a new workspace, which counts toward `LAB_MAX_WORKSPACES` until it expires.

#### Undoing changes

| Action | Puts back | Leaves alone |
|---|---|---|
| **✕** in Active edits, under “Changes to the model” | that one intervention | everything else |
| **Reset this tensor** in Weights | one tensor, to its loaded values | other tensors, text, interventions |
| **Put every switch back** in Surgery | the Surgery switches | weights, text, interventions |
| **Reset all weight changes** (Weights, Training, Active edits) | every weight, to its loaded values. This erases all training and all manual weight edits together | text, interventions, sampler and other model settings |
| **Restore my workspace (Esc)** in a lesson | the text, interventions, vectors, cache, sampler and its random state, Surgery switches and weights from the moment the lesson started | saved records and files. It is not available after loading another model during the lesson |
| Loading a model | starts that model fresh, with the default text and no edits | saved records and files |

Existing legacy `notebook-data/` records and legacy local files are left untouched on disk and are **not** automatically assigned to a new client by a first cookie; unrelated clients cannot inherit them. Legacy v1 requests still work with a cookie jar (for example `curl -c /tmp/gb.cookies -b /tmp/gb.cookies ...`) or an explicit `X-Lab-Workspace` header. A pre-existing v1 `frontend/dist` has no build stamp, so the next `./run.sh`/`./setup.sh` rebuilds it from current sources instead of serving stale UI; `LAB_DIST` can still point at a separately built current UI directory.

For a **trusted LAN** you must opt in explicitly. There is still no login, so do not expose this to an untrusted network:

    LAB_ALLOW_LAN=1 LAB_HOST=0.0.0.0 ./run.sh

Starting with a non-loopback `LAB_HOST` without `LAB_ALLOW_LAN=1` is refused. `LAB_ALLOWED_ORIGINS` (comma-separated) is only for explicit cross-origin setups; same-origin requests need no configuration.

The main settings: `LAB_THREADS` (CPU threads, default one per real core), `LAB_MODEL` (path to another Llama-architecture model folder), `LAB_MODEL_ROOTS` (`:`-separated local checkpoint roots shown in the picker; `models/` and the `LAB_MODEL` folder are always included; no network downloads), `LAB_MODEL_MAX_ALLOC_BYTES` (default 2 GiB), `LAB_MODEL_MAX_PARAMS` (default 500,000,000), `LAB_MODEL_MAX_SHARD_BYTES` / `LAB_MODEL_MAX_TOTAL_BYTES` (default 2 GiB each), `LAB_MAX_TOKENIZER_BYTES` (default 64 MiB), `LAB_NOTEBOOK_DIR` (legacy local notebook directory, left untouched) / `LAB_WORKSPACE_DIR` (owner/runtime data root), `LAB_WORKSPACE_TTL` (idle live-runtime expiry seconds, default 3600, `0` disables; never deletes saved records/files), `LAB_MAX_WORKSPACES` (default 8 active tab runtimes), `LAB_WORKSPACE_SILENCE` (seconds without a request after which a tab's place may go to somebody else, default 300), `LAB_WORKSPACE_LEAVE_GRACE` (seconds after a page's `pagehide` goodbye before its place may go to somebody else, default 30, never longer than `LAB_WORKSPACE_SILENCE`), `LAB_MAX_KEPT_WORKSPACES` (default 8 silent tabs with unsaved changes kept in memory beside the active ones) with `LAB_KEEP_FREE_BYTES` (default 2 GiB that must stay free for that), `LAB_MAX_FILE_BYTES` (default 5 MiB), `LAB_WORKSPACE_MAX_FILES` (default 64), `LAB_WORKSPACE_MAX_BYTES` (default 20 MiB), `LAB_FILE_TTL_SECONDS` (default file lifetime 24 h; overridden by explicit file retention) and `LAB_MAX_REQUEST_BYTES` (default 64 MiB).

### Local model registry (offline, inspect-before-load)

The model picker lists only safe local checkpoint directories below the configured local roots and never accepts an arbitrary filesystem path or remote code. `backend/lab/registry.py` validates `config.json`, `tokenizer.json`, safetensors headers (or `model.safetensors.index.json` shard indexes), expected keys, shapes, dtypes, tie rules, special token IDs, context length, file sizes and bounded memory estimates *before* allocating tensors or tokenizer objects. Rejections (missing shards, conflicting shapes, unsupported family, excessive allocation, malformed/partial files, bad special IDs, unsafe symlinks) are reported with structured reasons in the picker/catalog and leave the active model revision untouched. `backend/lab/interfaces.py` defines the model/tokenizer/adapter contracts; the existing Llama/SmolLM implementation is the first checked-in adapter. Checkpoint directories are read-only: edits happen only on workspace-scoped copies in memory, and original files are never rewritten. Unloading releases live model memory while keeping durable owner records/files available. Displayed parameter counts, capability flags and memory estimates are derived metadata; authoritative logits, hooks, cache, edits, gradients and stop decisions remain in Python and are bound to the active `model_revision`.

### Model families and tool limits

The loader is chosen from `model_type` in `config.json`, never from the folder name.

| Family (`model_type`) | Loads | Not supported |
|---|---|---|
| Llama style (`llama`, including SmolLM2) | RoPE decoders without projection biases, grouped-query attention, tied or untied output, linear position scaling | other RoPE scaling types, partial or interleaved RoPE, biases, quantized files, third-party mixture-of-experts files |
| Qwen2 style (`qwen2`) | the same, with biased query, key and value projections and an optional sliding window | the same scaling, RoPE, quantization and expert limits |
| Mistral style (`mistral`) | the same as Llama style, with an optional sliding window on every layer | the same |
| GPT-2 style (`gpt2`) | learned positions, LayerNorm, plain GELU MLP, tied output. See [the adapter](#gpt-2-style-local-adapter) | RoPE and gate controls |
| Made in **Train your own** or **Model builder** | tiny byte-tokenizer decoders trained from scratch in about a minute (**Train your own**), or untrained versions of the families above plus mixture of experts, encoder, encoder-decoder, state-space and hybrid models (**Model builder**) | |

A model that loads may still not fit every tool. These limits were checked with the default model and the tiny presets from Model builder:

| Tool | Llama, Qwen2, Mistral style | GPT-2 style | Mixture of experts | Encoder, encoder-decoder, state-space, hybrid |
|---|---|---|---|---|
| Flow | yes | yes | yes, without the neuron steps when the opened layer uses experts | its own workbench or a note instead of the walk |
| Debug | yes | yes | yes | its own stepping workbench |
| Overview, Tokens, Weights | yes | yes | yes | yes |
| Embeddings, Attention, MLP, Residual, KV cache, Sampling | yes | yes, without RoPE and gate controls | yes. The MLP neuron view covers layers without experts | no. The page says so and links to the right workbench |
| Teach it something else (quick training) | yes | yes. Some choices of which weights to train need Llama-style names | yes | no |
| Backward pass trace, Optimizer step, Fit a tiny model, Fine-tuning and LoRA, Preference learning, Distillation | yes, within the memory limits | no | no | no |

Each workbench reports the reason in its own `state` response, for example `gpt2_backward_unsupported`. Models made in **Model builder** start with random weights and write nonsense until trained; models made on **Train your own** are trained from scratch in place and are not marked untrained.

### GPT-2-style local adapter

`backend/lab/gpt2.py` adds a second local adapter (`gpt2-local`) selected from `config.json` `model_type: "gpt2"` (never from a filename). The supported subset is: canonical GPT-2 geometry (`n_embd`, `n_head`, `n_layer`, `n_positions`, `n_inner` or `4*n_embd`, `vocab_size`; the Llama-style geometry names are accepted only as aliases when the GPT-2 keys are absent), `activation_function` in `gelu_new`/`gelu`, `layer_norm_epsilon`, `resid_pdrop`/`embd_pdrop`/`attn_pdrop` (validated and recorded; inference runs in eval mode so dropout is the identity and consumes no RNG), `tie_word_embeddings=true`, standard special token IDs, and a validated local byte-level BPE tokenizer (plain continuation template when chat delimiters are absent). Weights must be native GPT-2 tensors with the optional `transformer.` prefix: `wte.weight`, `wpe.weight`, `h.{i}.ln_1/ln_2.{weight,bias}`, `h.{i}.attn.c_attn.{weight,bias}` (Conv1D `[in, out]`, fused `[d, 3d]` q|k|v layout), `h.{i}.attn.c_proj.{weight,bias}`, `h.{i}.mlp.c_fc.{weight,bias}`, `h.{i}.mlp.c_proj.{weight,bias}`, `ln_f.{weight,bias}`. The LM head is tied to `wte.weight`; an explicit `lm_head.weight` is rejected. Non-square Conv1D tensors in transposed `[out, in]` orientation are rejected with a `shape_mismatch`/`transposed_weight` diagnostic. Explicitly unsupported flags include `scale_attn_by_inverse_layer_idx`, `reorder_and_upcast_attn`, `scale_attn_weights=false`, `add_cross_attention`, `is_decoder=false`, untied embeddings, non-empty `pruned_heads`, non-absolute position embeddings, rotary scaling fields, GQA/MQA, non-LayerNorm norms, non-GELU activations, and `attention_bias`/`mlp_bias=false`.

GPT-2 uses learned absolute positions (`wte[id] + wpe[position]`, integer positions in `[0, n_positions)` with explicit overflow rejection), pre-LayerNorm with mean subtraction and bias, ordinary causal MHA, fused QKV projection with `q_proj`/`k_proj`/`v_proj` slice operations, plain GELU MLP (`c_fc -> GELU -> c_proj`), final LayerNorm and tied LM head. The debugger emits equivalent hook/event boundaries with the GPT-2 differences: `position_embed`/`embed_add` replace `position_setup`/`rope_q`/`rope_k`; `qkv_proj` is followed by slice events; norm events expose stored bias inspection; the MLP has no `gate_proj`. RoPE and gate controls are disabled with explicit reasons in the API, Surgery workbench and QKV/MLP inspectors. The Position workbench exposes an authoritative learned position-table lookup; fused QKV slice weight edits accept tensor names such as `transformer.h.0.attn.c_attn.weight[q]` (or a `slice: "q"|"k"|"v"` parameter) and edit only that stored slice. The finite context limit is enforced in forward, session commits, position lookups and runner stop decisions; authoritative math stays in Python and remains bound to the active `model_revision`.

## Development

Run everything from the repository root. The interface scripts are in `frontend/package.json`; `npm --prefix frontend run …` runs them without changing directory.

### Set up

    ./setup.sh --dev          # the normal setup, plus pytest and httpx

### Work on the interface with live reload

This needs two terminals. Both commands keep running until you press `Ctrl+C`.

    # Terminal 1: the server, told to accept requests from the development page
    LAB_ALLOWED_ORIGINS=http://localhost:5173 ./run.sh

    # Terminal 2: Vite, on http://localhost:5173
    npm --prefix frontend run dev -- --host localhost

- Vite passes `/api` to `http://127.0.0.1:8800`, which is set in `frontend/vite.config.ts`. A server on another port is not used.
- Without `LAB_ALLOWED_ORIGINS` the server answers the page with 403 `invalid_origin`. If Vite picks another port because 5173 is taken, use the address it prints.
- The `dev` script on its own (`vite --host`) listens on every network interface. `-- --host localhost` keeps it on this computer.

### Checks that finish on their own

They need `./setup.sh --dev`, and no running server.

    npm --prefix frontend run typecheck                           # tsc -b
    node --test --test-concurrency=1 frontend/tests/*.test.mjs    # interface unit tests
    node scripts/check_glossary.mjs                               # every <Info term> has a glossary entry
    .venv/bin/python -m pytest backend/tests                      # server tests; loads the default model
    .venv/bin/python scripts/frontend_build_stamp.py --check      # is frontend/dist built from the current source?

- `typecheck` and `build` can update `frontend/tsconfig.tsbuildinfo`, a tracked cache file. `git restore frontend/tsconfig.tsbuildinfo` undoes that.
- Run the interface tests one file at a time the first time. In parallel, the test files can race to create Vite's cache in `frontend/node_modules/.vite` and fail with `ENOTEMPTY`. Once the cache exists, `node --test frontend/tests/*.test.mjs` is faster.
- `test_v2_edit.py::test_q_edit_matches_direct_scores_parent_untouched_undo_and_retry` compares one value to within 1e-12. On some CPUs it differs by about 5e-7 and the test fails. That is a rounding difference, not a broken install.
- `test_flow_cold_200_tokens_seeds_cache_and_fast` has a time limit of 1,500 ms. Other work on the computer slows it, so if it fails, run it again on its own. See [Flow at 200 tokens](#flow-at-200-tokens).

To build the interface without touching `frontend/dist`, for example while a server is using it:

    npm --prefix frontend run build -- --outDir /tmp/glassbox-ui --emptyOutDir
    LAB_DIST=/tmp/glassbox-ui LAB_PORT=8941 .venv/bin/python backend/server.py

This starts the server directly, because `./run.sh` rebuilds `frontend/dist` whenever the source has changed.

### Checks that need a server and a browser

`frontend/scripts/check-flow.mjs` drives Flow in Chrome or Chromium. It needs Node 22 or newer, and refuses port 8800 unless told otherwise, so start a separate server for it.

    # Terminal 1: a server of its own, with its own storage
    LAB_PORT=8941 LAB_WORKSPACE_DIR="$HOME/.cache/glassbox-check" ./run.sh

    # Terminal 2: one suite, or leave --suite out to run all of them
    node frontend/scripts/check-flow.mjs http://127.0.0.1:8941 --suite=steps

Suites: `still`, `edges`, `walk`, `steps`, `layout`, `prompts`, `speed`, `models`, `path`, `resilience`. Pass `--chrome=/path/to/chrome` if it does not find a browser. `speed` measures time, so run it alone. Each browser uses a workspace, so running several suites at once can reach `LAB_MAX_WORKSPACES`.

`scripts/bench_v1.py` measures the default model on this machine: `.venv/bin/python scripts/bench_v1.py --trials 7`.

## Sparse features and linear probes

The **Experiments** tab includes **Inspect sparse features and probes** backed by `backend/lab/features.py` and additive `/api/features/*` routes. The workbench captures bounded activations at declared hook sites (or uses a deterministic separable synthetic fixture), fits a train-only binary linear probe and a tiny sparse autoencoder, and explores the learned directions in 3D; v1 inference, training, session/cache/RNG, tracing and all earlier feature state are untouched when unused. Collection and fitting trust only the train split, preserve the live model/session/RNG, and write no files; derived coordinates, labels and hypotheses are labelled as such.

Routes: `GET /api/features/state` (active model binding, capture/fit/selection/steering/hypotheses/last result/events), `GET /api/features/definitions` (optional `?download=1`; formulas, bounds and labels), `POST /api/features/capture` (`source`: `synthetic` or `model`, dataset/site/layer/label rule/splits/row and token caps), `POST /api/features/fit` (SAE width/sparsity/steps/lr, probe steps/lr/l2, seed), `POST /api/features/select`, `POST /api/features/hypothesis`, `POST /api/features/steer` (ablation/steering of the selected decoded feature with reconstruction residual retained, compared with seeded random-feature and random-direction controls), `POST /api/features/reset` and `GET /api/features/export` (optional `?download=1`). A zero intervention is checked for clean-parity logits.

Limits and labels: capture ≤512 samples (default 256), 32 rows/split, 64 tokens/row, 64 completions, 32 MiB capture budget, 20,000 chars/row; SAE width 1–32 (default 8), sparsity 0–10, 1–300 train steps, lr 1e-4–1.0; probe 1–500 steps, lr 1e-4–2.0, L2 0–1; synthetic fixture 2–256 samples per split (defaults 96/32/32), dim 4–128, strength 0.25–10, noise 0.05–5; steering strength ≤20, ≤4 random controls, 5 top activating spans; user interpretations are stored only as unverified ≤120-character hypotheses. Basis/capture/model fingerprints bind results; a stale basis or cross-binding request is refused with structured reasons rather than silently comparing incompatible spaces. For checks see [Development](#development); focused backend checks live in `backend/tests/test_v2_features.py`.

## Guided tour and lessons

The **Guided tour** button (top right) opens 17 hands-on lessons (90 steps, about 88 minutes in all), with
counts calculated dynamically from `LESSONS`: sampling, temperature, tokens and templates, attention heads,
induction heads, the logit lens, steering, KV-cache memory, activation patching, breaking then retraining the
weights, the image-token trace, the sparse-feature probe, and five lessons with checked exercises:
**From prompt to next token**, **Change one attention head**, **Find a cache error**, **Build a tiny model** and
**Trace a weight update**. A lesson card follows you across tabs, can dock/floating/resize, captures a Python
pre-lesson workspace baseline, and ticks steps only from computed state. **Escape** restores the baseline and
leaves the lesson; resettable challenges restore the baseline while keeping the lesson open. Unsupported steps
for the active model show a reason and can be skipped explicitly. Lessons live in `frontend/src/tour/lessons.tsx`.

`backend/lab/lessons.py` adds additive `/api/lessons/*` routes:
- `GET /api/lessons/state` returns searchable operations with units, shapes, definitions, substitutions and
  live tables: softmax **prompt to next token** (isolated clone of the live session), **changing one head**
  (query/key dot product, scaled score, softmax denominator, value mix, GQA mapping, shapes), **cache error**
  accounting (ghost/stale slots and exact fp32 bytes), **tiny model builder** parameter arithmetic and shapes,
  and **AdamW weight-update** trace using the real `lab.optimizer.adamw_update` on a labelled scalar fixture.
  Every payload is labelled derived/measured and bound to `model_revision` and session revision.
- `POST /api/lessons/start|escape|reset|skip` manage the baseline snapshot (context, cache tensors/meta,
  sampler RNG, interventions, vectors, knobs, branches and modified weight tensors) and explicit unsupported-step
  skips with reasons. `POST /api/lessons/challenge` runs live or input challenges and returns retryable computed
  feedback; wrong edits never count as success. `GET /api/lessons/definitions` exposes metadata.

`frontend/src/tabs/Learn.tsx` indexes operations, tools, all glossary entries, concepts and lessons with keyboard
filtering/search; `frontend/src/shell/` adds `Ctrl/⌘ K` command search, a discoverable shortcut dialog (`?`),
and layout presets/docking/resizing/saved selections (`frontend/src/layout/store.ts`). Beginner, detailed and
custom layouts change text scale, density, context-panel dock and lesson-panel dock; dock separators are
focusable and resize with arrow/Shift-arrow/Home/End keys. Named selections save the layout plus current tab
and lesson. New CSS uses no animations or transitions, preserves focus rings and wraps long localized labels
at narrow widths and high zoom. Six missing glossary references in `EvaluationWorkbench` and
`PreferenceWorkbench` were resolved with accurate entries (`eval_nll`, `bits_per_byte`, `calibration`,
`policy_gradient`, `reward_model`, `evaluation`) without changing the checker.

Verification at the time (ticket 59): `node scripts/check_glossary.mjs` passes; `tsc --noEmit` passes; a temporary-output Vite
build was served on an isolated port (`LAB_PORT=8899 LAB_DIST=/tmp/...` with temporary private workspace roots)
and driven with WebGL-disabled Playwright using keyboard interactions: command search, Learn search and
substituted equations, glossary, layout presets/resizer/saved selection, keyboard completion of all five new
lessons with computed checks and retryable wrong edits, Escape baseline restoration (tokens/interventions/cache,
including the cache ghost reset), dynamic 17-lesson/90-step counts with ticket 55/58 lessons, narrow 390px +
135% scale horizontal fit, long localized label wrapping and theme contrast. v1 Flow remains present and
unchanged when lesson/layout features are inactive.

## Flow (step-by-step path)

Opening **Flow** (`#flow`) starts fresh visitors on the **Short walk** (`#flow/short`, `#flow/short/<stop>`): 12 stops around the 3D world (`job`, `tokens`, `numbers`, `alone`, `layers`, `look`, `add`, `think`, `every`, `compare`, `pick`, `again`). Each stop's **Look closer** fold links to its matching full steps, and **← Back to the short walk** stays while you move through full steps and after a reload (`sessionStorage` key `glassbox.flow.fromShort`), clearing when you choose **Every step** or go back.

**Every step** (`#flow/walk`, `#flow/walk/<step>`) follows one real prediction step by step — from the task and tokens, through one layer's attention and MLP, across the rest of the layers, and out to sampling, appending, KV caching, stopping, and a one-sentence recap. The numbers come from the server for your text, each step shows *Why it is needed*, *What happens*, and an optional *The exact numbers* fold.

**Every step** has **45 possible steps** in 8 chapters (`frontend/src/flow/walk/plan.ts`) and shows the ones that apply. No model has all 45, because learned positions and RoPE each have their own step.

| Loaded model and text | Steps shown |
|---|---|
| SmolLM2-135M-Instruct, default chat text | 44 |
| SmolLM2-135M-Instruct, plain text | 43 (no chat format) |
| SmolLM2-135M-Instruct, plain text of one token | 39 (nothing earlier to look at) |
| Two-layer Llama, Qwen2, Mistral or GPT-2 style preset, plain text | 43 |
| Two-layer mixture-of-experts preset, plain text | 40 (no single bank of neurons in the opened layer) |
| Encoder, encoder-decoder, state-space or hybrid | no walk |

The walk opens the layer with the clearest look at your text, so for a mixture-of-experts model the count can change with the text; it also changes when you switch parts off in Surgery. A link to a step that does not apply opens the next one that does.

From any step you can open the **Short walk** (`#flow/short`) or the **Map** (`#flow/transformer`), or click **Everything about … ›** on any step to open that part's full page and jump straight back to your exact step. An old `#flow/glass` link opens the Every layer step. Your chosen mode and last place are remembered in the URL and in `localStorage` (`glassbox.flow.mode`, `glassbox.flow.short`, `glassbox.flow.step`).

The same 3D world appears in four other places: a low chapter overview at the start of each chapter in **Every step** (with **Hide 3D overview** / **Show 3D overview**, remembered in `localStorage` as `glassbox.flow.chapterBands`), the layer-by-layer ride on **Every layer**, the moving **Map** tower on `#flow/transformer`, and a close-up floor slice on each **layer page** (`#flow/layer-N`). Each falls back cleanly when 3D is unavailable or `data-force-no3d="1"` is set.

Reader-facing pages (Flow, the side panel, Attention, MLP, Residual and Debug) count tokens from 1; layers and heads stay counted from 0 (0 to 29 and 0 to 8 on SmolLM2-135M). KV cache labels `slot (from 0)`, `position (from 0)` and `context index (from 0)`. Attention and MLP open on Flow's clearest look (`clearestLook`) unless you pick another layer or head or a lesson is active.

## What each page shows and changes

The app has 18 destinations (`frontend/src/shell/sections.ts`). Flow, Debug, Learn and Guided tour are in the top bar, the pages from Overview to Sampling are under **Explore**, and those from Weights to Experiments are under **Tinker**. Some tools need a certain kind of model; see [Model families and tool limits](#model-families-and-tool-limits).

| Page | You can see | You can change |
|---|---|---|
| Flow | 12-stop short walk in 3D (`#flow/short`), every step (`#flow/walk`, with chapter 3D overview and layer ride), 3D transformer map (`#flow/transformer`), 3D layer slices (`#flow/layer-N`), and full part pages (`#flow/a-z`) | prompt, layer/head to inspect, sampling settings, and step-specific live controls |
| Debug | a picture of where the run is, one real operation at a time; in folds: the exact numbers of the step, the text, the output and sampler, recorded steps, tensor slices and charts, 3D, before/after comparison of an edit, the activity log | where to pause (step, run until, breakpoints, bookmarks), settings for a new run, and reversible edits in a side copy that leave the main run untouched. While a run is open, other pages cannot edit or generate |
| Overview | a map of the whole model with your text’s own numbers, architecture, parameter counts, 3D activation skyline, two models compared on the same input | the loaded model (load, swap, unload), files in your private workspace |
| Tokens | tokenizer, BPE merges step by step, vocabulary, chat template | template, positions, attention masking, insert by id |
| Embeddings | 3D embedding space, neighbours, vector arithmetic | soft tokens, swap embedding rows, embedding noise |
| Attention | every head's pattern, head atlas (prev/sink/induction/entropy), RoPE frequency contributions | ablate heads (zero/mean/scale), attention temperature, block or force attention |
| MLP | top neurons, sparsity, what each neuron promotes | clamp/zero/scale neurons, neuron steering vectors |
| Residual | logit lens, direct logit attribution, norms, 3D token trajectories | steering vectors (contrastive, random, from activations) |
| KV cache | 3D cache, per-slot K/V vectors, stale-vs-fresh diff, hit/miss counters | stale-cache policy, evict, mask, scale, noise, copy slots, implant memories |
| Sampling | every sampler stage, the random draw, history, beam tree, many samples, constrained parser state/allowed bytes/token masks/sampler-order normalization, local mock tool template/context trace | temperature, top-k/p, min-p, typical, penalties, n-gram, XTC, mirostat, seed, chain order, logit bias, manual token choice; step through speculative draft/verify/decide/bonus rounds with independent caches and RNG streams; literal/JSON-schema masks, mask timing, schema/arguments/result editing with undo |
| Weights | heatmaps, histograms, singular values, diffs | set values, noise, scale, prune, quantize, low-rank, shuffle, reset |
| Surgery | what each switch does to the running model; exact, windowed and chunked long-context passes compared | RoPE base/scale, norms, ε, attention scale, causal mask, activation fn, layer order (skip/repeat/reorder), context window |
| Train your own | fast CPU scratch training (`llama_2l_byte`, Small/Medium/Large) on Grimms’ fairy tales, Alice in Wonderland or in-memory own text, with live loss/sample curve | a tiny byte model trained from scratch and saved under Models you have made |
| Model builder | parameter and memory estimates before you build, operation shapes, encoder and cross-attention, state-space and mixture-of-experts workbenches | the design of a tiny model; create, save and reload it |
| Training | see the table below | the model's weights, from text |
| Experiments | how much each of your tokens mattered for the guess, measured by hiding it; then see the table below | hide a token and see the new guess; mostly isolated runs that leave your workspace alone |
| Learn | 5 worked examples with formulas, assumptions and common mistakes, each labelled “from the loaded model”, “preview” or “fixed example”; 193 glossary entries, concepts, and an index of tools and lessons | resettable challenges |
| Guided tour | 17 lessons, with steps ticked from what the app measures | your workspace, until you press **Restore my workspace** |

Every page under Explore and Tinker, and Debug, is built from `Page` and `Fold` in `frontend/src/shell/Page.tsx`: one sentence, one picture and one main button, then the tools in folds that load when they are first opened. The sizes and wording rules are checked by `frontend/tests/`. The tools of Training and Experiments:

| Page | Group | Tools |
|---|---|---|
| Training | Start here | Teach it something else (gradient descent on any text and a chosen set of weights, with loss curve and before/after loss per token); Did it forget anything? |
| Training | Prepare text | Prepare your own text (corpus); Learn where to cut the text (tokenizer); Make practice pieces from the text (batches and masks) |
| Training | One update, up close | How wrong was the guess? (loss); Which numbers caused the mistake? (backward pass); How far does each number move? (optimizer step) |
| Training | Longer training | Train a tiny model for longer; Change only a small part of the model (fine-tuning and LoRA); Learn which of two answers is better (preference learning); Let a small model copy a bigger one (distillation); How good is it on text it has not seen? (evaluation and saved snapshots) |
| Experiments | Start here | What did your changes to the model do? (with and without your edits); Where inside does the answer come from? (activation patching); Which tokens mattered, measured two ways (gradient × input, and occlusion) |
| Experiments | Tools of their own | Which patterns does it react to? ([sparse features and probes](#sparse-features-and-linear-probes)); Let it look things up in documents ([retrieval, RAG](#local-document-retrieval-and-promptcontext-experiments)); How does a picture become tokens? ([image to tokens](#tiny-local-vision-language-adapter)); What does it cost to run? ([memory, precision and speed](#runtime-measurement-cost-charts-and-precision)); Save your experiments and compare them (saved runs and sweeps) |
| Experiments | Look inside a paused run | Swap or remove one part and measure (patching and ablation); Follow several answers at once (branch search); Who looks back at whom (attention graph); All the numbers of a run as a block (activation volume); The numbers of each layer as paths in 3D (embedding geometry); Where the model keeps its numbers (cache and parameters) |

The tools under Look inside a paused run read a run that waits in Debug. One button there sets it up, after saying what it will do. Opening a tool never runs anything.

## Speculative decoding

The **Sampling** tab includes a **Step through speculative decoding** workbench backed by
`backend/lab/speculate.py` and additive `/api/speculate/*` routes (v1 generation, live session,
sampler and all earlier feature state are untouched):

- `GET /api/speculate/state` — model-revision-bound target/draft catalog (registry, built models,
  adaptation copies and ticket-51 standalone distillation exports with inspect-before-load
  compatibility reasons), memory estimates/limit, definitions and current engine state.
- `GET /api/speculate/definitions` (optional `?download=1`) — formulas, limits, prohibited
  sampler combinations, labels and reuse notes.
- `POST /api/speculate/start` — selects a compatible local draft (or clones the active target id)
  and an explicit prompt, bounded `block_size` (1–16), `max_tokens` (1–64), draft/target policies
  (`greedy` or categorical `sample` with temperature 0.05–10 and independent seeds), optional
  labelled `force_reject_at` demonstration control and cache-parity toggle. The draft is loaded
  only if target + draft estimated allocation fits within `LAB_SPEC_MAX_TOTAL_BYTES` (default 3 GiB).
- `POST /api/speculate/step` — advances exactly one phase/decision boundary: `prompt` prefill,
  `propose` bounded draft block (per-token draft RNG draws), `verify` one target forward over the
  block, `decide` one draft position (accept or correction + rollback), then `bonus` after full
  acceptance. Nothing runs between calls while paused.
- `POST /api/speculate/run` — bounded loop over the same stepped boundaries (`max_steps` 1–512);
  `POST /api/speculate/cancel` sets a cancellation event handled only at phase/decision
  boundaries, leaving the engine paused and resumable without partially committing a decision.
- `POST /api/speculate/parity` — authoritative fresh full recompute over prompt+emitted tokens
  compared with the incremental target/draft KV caches and stored next-token logits (tolerance
  `1e-4`). Parity also runs automatically after rollback corrections and bonus appends when enabled.
- `POST /api/speculate/reset` — clears the engine; `{"unload_draft": true}` also releases the loaded
  draft model. Model swap/revision/weight changes invalidate and release both engine and draft.

Math and behavior:

- Draft policy `q` and target policy `p` are normalized full-vocabulary categoricals: greedy is
  one-hot argmax (lowest id on exact ties); sample is `softmax(logits / temperature)`.
- Greedy verification accepts a draft token iff it equals the target argmax; the first
  disagreement emits the target argmax correction, truncates both caches to the accepted prefix
  and discards the rejected suffix.
- Stochastic verification accepts `x ~ q` with probability `min(1, p(x)/q(x))` using a target
  uniform draw; on rejection a correction is sampled from `max(0, p - q)` normalized to sum 1
  (zero-mass forced/identical fallback is labelled), using the independent target RNG stream.
- A fully accepted block emits one bonus token from `p_K`; actual tokenizer stop tokens
  (`eos_id` plus token 0 only when 0 is the tokenizer eos_id or a special token; an ordinary
  token id 0 is not EOS) short-circuit via the shared `runner.evaluate_stop_decision`
  (`strict_tokenizer_eos=True`) policy (no bonus after EOS/length/context stop).
- Draft and target keep independent KV caches, token/position lists and `torch.Generator` streams.
  Categorical draws reuse ticket-19 `select_from_cdf` and digests use `rng_digest`.
- Prohibited combinations are reported with `prohibited_sampler_combination`: `top_k`, `top_p`,
  `min_p`, `typical_p`, history penalties, n-gram bans, XTC, mirostat, logit biases/interventions,
  stop strings and custom sampler orders, plus mismatched tokenizer/vocab/EOS or non-causal models.
  Exactness requires categorical `p`/`q` on one shared support with independent randomness.
- Displayed values are labelled: authoritative Python/PyTorch calculations (logits, probabilities,
  ratios, residuals, caches, parity), derived metadata (top-k bars, omitted tails, acceptance rate,
  rollback totals, memory estimates), sampled tokens/draws, measured wall-clock timings (excluding
  user pause time) and phase/isolated state. No speedup is guaranteed.

## Constrained decoding and local mock tool exchange

The **Sampling** tab includes a **Constrain decoding and inspect tool messages** workbench backed by
`backend/lab/structured.py` and additive `/api/structured/*` routes. v1 generation, training, live
session/cache/RNG, the ticket-52 speculative workbench and all earlier feature state are untouched;
model swap/revision/weight/tokenizer changes invalidate and release the isolated constrained engine,
tool exchange and tokenizer trie.

Routes:

- `GET /api/structured/state` (and `GET /api/structured/tool/state`) — model-revision-bound target,
  tokenizer stop policy, vocab summary, bounded state of the structured engine, tool exchange,
  last constrained-vs-unconstrained comparison, definitions and labels.
- `GET /api/structured/definitions` (optional `?download=1`) — supported literal choices and JSON
  Schema subset, all bounds, finite-state/UTF-8 rules, stop policy, mask/sampler-order rules, tool
  exchange escaping rules and undo semantics.
- `POST /api/structured/start` — creates an isolated engine with raw prompt or prompt ids, constraint
  (`literal` choices, `json_schema` schema, or `none`), bounded `max_tokens` (1–64) and
  `max_output_bytes` (4–1024), `mask_stage` (`pre_chain`/`post_chain`), and sampler config
  (sample/greedy/mirostat, temperature, top-k/p/min-p/typical, penalties, n-gram, XTC, mirostat,
  seed, custom stage order, optional logit bias; `ignore_eos=true` and text stop strings rejected).
- `POST /api/structured/step` — advances one token (sampled by the configured chain, or manual
  `token_id`), returning the chosen token, parser state before/after, mask summary, sampler stages,
  normalization and next preview; a manual token outside the mask (including early EOS) returns
  409 `constraint_conflict` and mutates no parser/cache/output/RNG state.
- `POST /api/structured/run` — bounded loop (`max_steps` 1–256) to complete/length/EOS/budget or dead
  end; `POST /api/structured/undo` pops the last committed decision and restores parser state,
  output bytes/tokens, KV cache prefix, stored logits, sampler RNG/mu, history and diagnostics;
  `POST /api/structured/reset` clears the engine and KV cache while retaining the last constrained
  summary.
- `POST /api/structured/compare` — resets the constrained engine/cache and runs an unconstrained
  baseline with the same prompt and sampler configuration, leaving the baseline active and returning
  a side-by-side constrained vs unconstrained summary.
- Local mock tool exchange: `POST /api/structured/tool/start` (tool schema, prompt, bounded settings),
  `tool/step`, `tool/run`, `tool/define` (editable name/description/parameters schema),
  `tool/arguments` (editable arguments JSON, validated against the schema), `tool/serialize_call`,
  `tool/result` (user-supplied deterministic result string, data only), `tool/continue` (next
  assistant turn from the committed context), `tool/undo` and `tool/reset`.

Grammar and mask behavior:

- Literal choices compile to a byte trie (1–16 non-empty choices, ≤128 chars each, ≤512 total bytes).
  JSON schemas compile to a bounded parser (≤12,000 schema chars, depth ≤4, ≤96 nodes, ≤16 object
  properties, ≤16 array items with default max 4, strings ≤64 code points with default max 32,
  numbers ≤24 chars) supporting `type` (object/array/string/integer/number/boolean/null), primitive
  `enum`/`const`, closed `properties`/`required` (`additionalProperties=false`), `items`/`minItems`/
  `maxItems`, `minLength`/`maxLength`, and `minimum`/`maximum`/`exclusiveMinimum`/
  `exclusiveMaximum`. References, unions/intersections/negation, conditionals, regex patterns,
  `uniqueItems`/`multipleOf`, open objects and unbounded containers are rejected with
  `invalid_schema`, reason and path. JSON output is compact (no insignificant whitespace).
- Strings support strict UTF-8 raw bytes and JSON escapes (`\" \\ \/ \b \f \n \r \t \uXXXX`,
  surrogate pairs). Enum/const strings and property keys match decoded characters, so raw UTF-8 and
  escaped forms (including `\uXXXX` surrogate pairs) are constrained byte-by-byte. Multi-byte
  UTF-8 code points may be split across tokens; only legal continuation bytes matching allowed
  targets remain allowed, and state reports pending continuation bytes. Complete output is decoded
  with `json.loads` and exposed both as raw preview and compact normalized JSON.
- Token masks are computed by walking a trie of exact token piece bytes from the parser state, so
  one token can span syntax boundaries (for example `":`, `",`, `,"` or a closing brace plus quote).
  The API returns the complete little-endian bitmask (`allowed_bits_b64`), sha256, counts, top
  allowed token continuations with next parser state, and top masked raw tokens with mask reasons.
- Stop policy uses actual tokenizer stop ids (`eos_id`; plus token 0 only when 0 is the tokenizer
  eos_id or a special token). An ordinary token id 0 is decoded by its bytes like any other token;
  stop/EOS tokens are masked until the parser is accepting and only then permitted to terminate.
- `pre_chain` applies the mask as `-inf` logits before raw softmax and every configured sampler stage
  (filters only see allowed tokens; all-filtered fallback restores masked raw logits); `post_chain`
  runs stages on raw logits then intersects/renormalizes the final support and reports
  `sampler_no_allowed_survivors` if filters removed every allowed token. Previews run on cloned RNG;
  normalization reports raw allowed mass, surviving mass, renormalization factor, entropy and stage
  traces. Shared `runner.evaluate_stop_decision` keeps legacy v1 semantics by default and gains an
  explicit `strict_tokenizer_eos=True` path used by structured decoding and ticket 52.
- Undo covers token decisions and tool exchange actions; budget exhaustion (token, output-byte,
  result-character, message and context-token budgets), no-allowed-survivor dead ends and conflicts
  (early EOS, invalid schema/arguments, stale schema after serialization, stage violations) are
  reported without silently mutating committed state where applicable; undo restores the previous
  snapshot.
- Tool exchange is a local mock only: arguments (model-generated under the tool parameters schema or
  user-entered) and user-supplied result strings are data and are never executed; no external tool or
  network is contacted. The assistant tool call is serialized as
  `<tool_call>{"name":...,"arguments":...}</tool_call>`; the result as
  `{"tool":...,"result":"..."}`. Characters `<`, `>`, `&` and tokenizer special-token strings in JSON
  data are written as JSON `\uXXXX` escapes (decoding to the identical value), so injected markup
  such as `<|im_end|>`, `<script>` or `</tool_call>` stays literal data: content tokenization is
  checked to contain zero special token ids, a counterfactual unescaped encoding is shown, and all
  displays render text/data as text. Traces show raw data, escaped content, rendered template
  segments/text, token ids with template/content/special provenance, and the next-context token diff
  (common prefix, replaced suffix, appended tokens). The default test schema/fields use a closed
  object with string/integer bounds; no live external actions are supported.

## Local document retrieval and prompt/context experiments

The **Experiments** tab includes a **Retrieve local documents into a prompt** workbench backed by
`backend/lab/retrieval.py` and additive `/api/retrieval/*` routes. It indexes only explicitly selected
private workspace files, compares lexical and embedding rankings, builds an exact escaped prompt, and
runs paired with/without-context generation plus measured target-score and source-attention
experiments. v1 generation, training, live session/cache/RNG, ticket 53 constrained decoding and all
earlier feature state are untouched; model swap/unload/weight/tokenizer changes and selected-file
deletion or modification invalidate and release the index and results.

Routes:

- `GET /api/retrieval/state` — model-revision-bound target, available private workspace files (opaque
  ids/names), versioned index summary/chunks/neighborhood coordinates, last retrieval (both rankings),
  exact serialized prompt, paired generation, target measurement, attention links, invalidation
  record, events and labels. Available while a model is unloaded (available=false) so files remain
  inspectable.
- `GET /api/retrieval/definitions` (optional `?download=1`) — chunking/pooling formulas, similarity
  formulas, tie-break, prompt serialization/escaping/truncation rules, paired generation/target-score
  semantics, attention-link aggregation, bounds and labels.
- `POST /api/retrieval/index` — `file_ids` (explicit selected workspace files, 0–12), editable
  `chunk_length` (16–800 chars, default 160), `overlap` (0 ≤ overlap < chunk_length, default 32),
  `pooling` (`mean`/`max`/`first`/`last` over token embedding rows, default `mean`). Reads only valid
  UTF-8 text (≤120k chars/file, ≤200 chunks total) from the current workspace's private file store;
  empty documents/empty selection produce an empty 0-chunk index. Each chunk records `chunk_id`,
  source document/name/sha256, character and UTF-8 byte offsets, token count and vector norm. Indexes
  are workspace-scoped and versioned (`index_id`, `index_version`).
- `POST /api/retrieval/retrieve` — `query`, `method` (`lexical`/`embedding`/`both`), `top_k` (1–20),
  `min_score`/`threshold` (−1..1, default 0). Returns both rankings with transparent components:
  lexical TF-IDF cosine (`idf(t)=ln((N+1)/(df+1))+1`, raw term count `tf`, weight `tf·idf`, dot,
  query/chunk norms, matched-term products) and pooled-embedding cosine (dot, norms, pooling, dim).
  Scores are sorted descending with deterministic tie-break by `chunk_id` ascending; equal-score tie
  groups are reported. Threshold applies `score >= min_score` before top-k.
- `POST /api/retrieval/prompt` — `question`, ordered `included_chunk_ids`, `excluded_chunk_ids`,
  `max_prompt_tokens` (8–1024), optional `selected_chunk_id`. Conflicting/unknown chunk ids are
  rejected. Builds the exact serialized prompt with `<untrusted_context>` containing one markup-safe
  JSON object per included chunk (`chunk_id`, `source`, `char_offsets`, `text`), verifying escapes
  decode identically so `<`, `>`, `&` and tokenizer special markers stay data. Greedy prefix ordering
  keeps chunks until the next would exceed `min(max_prompt_tokens, model_context_limit)`; the tail is
  dropped (`truncated`, `dropped_chunk_ids`) and never serialized. State reports token count, budget,
  remaining tokens, included/excluded/dropped/omitted ids, token spans for each chunk's serialized
  entry/text (used for attention links), escaping summary and `citation_status`.
- `POST /api/retrieval/generate` — paired isolated forward generation with the exact with-context
  prompt and an exact without-context prompt for the same question (`max_new_tokens` 1–32, greedy or
  sample with temperature/top-k/top-p/seed, effective new-token count capped by model context limit).
  Optional `target` also returns the measured target score change: sum/mean log-probability of the
  exact target token sequence under each prompt (`delta = with − without`), computed from
  Python/PyTorch log-softmax; positive delta means higher likelihood, not factual verification.
- `POST /api/retrieval/score` — `target` measurement only against the current exact prompt/without-
  context prompt.
- `POST /api/retrieval/attention` — optional `chunk_id` and `target`; captures real `pattern` hook
  tensors from the with-context forward over prompt + target tokens, maps target-predicting query
  positions to token keys of the selected chunk's serialized text (fallback: entry line), and returns
  per-capture layer/head masses, top heads, top source key tokens, mean mass/fraction and per-chunk
  masses. If the selected chunk is not included in the submitted prompt, `selected_in_prompt=false`
  and no source links are reported. Attention links are derived measurements, never verified
  citations.
- `POST /api/retrieval/reset` — clears the index, prompt and results while keeping binding/state.
- The workbench includes a clickable 2D PCA neighborhood plot of pooled chunk embeddings, chunk
  include/exclude/reorder controls, rendered exact prompt, paired generation outputs, target score
  table, attention-link tables and explicit retrieval-vs-citation/untrusted-data labels. Selected
  source deletion invalidates the index; model revision/weight/tokenizer changes and unloading
  invalidate and release it (state shows the invalidation reason; retrieval returns 409
  `stale_index`). No hosted vector store or external service is used.

## Tiny local vision-language adapter

The **Experiments** tab includes **Trace an image into language tokens** backed by
`backend/lab/multimodal.py` and additive `/api/multimodal/*` routes. It wires a bounded local image
pipeline into a separate, compatible scratch decoder built from scratch by the ticket-35 builder:
16×16 resize, channel normalization, 4×4 patch grid, linear patch projection + explicit 2D positional
coordinates + learned position row, one tiny vision-encoder layer, and a two-layer GELU connector
(24→64→32) that supplies visual token embeddings through the decoder's `h0` input path. The active
workspace model, v1 text generation, session/cache/RNG, training and earlier feature state are
untouched; text-only generation remains usable without images.

The scratch decoder is a real owner-private builder checkpoint (Llama-style byte tokenizer, width 32,
2 layers, context 64) and stays randomly initialized/untrained; it is never swapped into the active
model. The bundled shape-caption fixture (circle/square/triangle/cross) is deterministic synthetic
16×16 data with synthetic captions. Before connector training every image-conditioned result is marked
as an untrained example.

Routes:

- `GET /api/multimodal/state` — active-binding (workspace model revision/weights/tokenizer), scratch
  decoder summary, owner workspace files, bundled synthetic fixtures, selected resized image/pixels
  and 16-patch summaries, last forward/trace/attention/logit result, connector status/digest, training
  history/status, owner-private checkpoints, invalidation record, events, limits, formulas and labels.
- `GET /api/multimodal/definitions` (optional `?download=1`) — image bounds/formats, resize/normalize/
  patchification/projection formulas, positional coordinates, connector/decoder splice, patch mask,
  prefix placement, target label mask, attention-link/logit-effect aggregation, checkpoint labels.
- `POST /api/multimodal/image` — load a bundled synthetic `fixture_id`, an owner-stored workspace
  `file_id`, or bounded `content_b64` (stored first in the owner-private workspace file store). Accepts
  only 8-bit non-interlaced PNG (gray/RGB/GA/RGBA, CRC checked) or binary PPM P6 / PGM P5 up to
  512 KiB, side 512 px, 262144 pixels; oversized inputs are refused with 413 before allocation.
  Resizes deterministically to 16×16, normalizes `(pixel/255−0.5)/0.5`, splits 4×4 patches of 48
  values in local-row/local-col/channel order, projects with `patch_proj` + learned position table,
  and returns exact patch bboxes/coordinates. Uploaded file state is freshness-checked by sha256/size.
- `POST /api/multimodal/forward` — editable `text` prompt, optional `target` caption, `patch_mask`
  (16 booleans; masked patches are omitted from encoder attention and the visual prefix),
  `prefix_index` (0..prompt token count), optional `label_mask` over target tokens, `selected_patch`.
  Returns sequence/position counts, target per-token losses and masked supervision counts, selected
  patch tensor stages (pixel patch → normalized values → projection → position → encoder → connector →
  decoder position), 3D location `[col, connector_norm, row]`, captured decoder `pattern`-hook
  attention links (outgoing/incoming/layer-head/top links) and encoder attention, next-token top-k,
  text-only baseline top-k (normal embedding path), measured logit effect vs text-only (max |Δlogit|,
  L2, KL, movers) and selected-patch ablation (same forward with selected patch masked).
- `POST /api/multimodal/train/start` / `reset` — resets connector to its seeded untrained
  initialization and creates a fresh AdamW run (`lr`, `max_steps`) on the synthetic fixture.
- `POST /api/multimodal/train/step` / `run` / `pause` / `resume` — real full-batch connector-only
  optimizer steps on complete-step boundaries; `run` checks pause before every update and stops when
  paused/completed; `step` performs an explicit bounded number of updates; history records batch loss,
  gradient norm and per-fixture losses. Vision encoder and scratch decoder never receive gradients.
- `POST /api/multimodal/checkpoints/save` — validates finite connector tensors and writes an
  owner-private atomic directory (`manifest.json`, `connector.safetensors`, optional
  `optimizer.safetensors`) with sha256 checksums, parameter shapes, step, lr, digests and labels.
- `POST /api/multimodal/checkpoints/reload` — validates manifest schema/version/checksums/tensor
  inventory/finiteness and vision+decoder config digests before replacing live connector/optimizer
  state; returns a forward-probe parity comparison (before load vs after load logits digest) and
  saved-connector digest match. `POST /api/multimodal/checkpoints/delete` removes a checkpoint.
- `POST /api/multimodal/reset` — clears the selected image, trace and volatile training run while
  keeping owner files and saved checkpoints.

The workbench shows the resized image with clickable 4×4 patch grid, editable patch-mask buttons,
prefix placement and target-label-mask checkboxes, a shared-Viewport selectable 3D patch grid (every
selection has exact tensor/norm/world values in the table), selected-patch tensor trace, attention
link tables, image vs text-only and selected-patch-ablation logit tables, and connector training /
pause / save / reload controls with loss chart and checkpoint parity. Model revision/weights/tokenizer
changes, selected-file changes/deletion and workspace release invalidate and release volatile image/
trace/training state and mark stale requests with 409 `stale_image`; saved checkpoints remain.

## Runtime measurement, cost charts and precision

The **Experiments** tab includes a **Measure memory, precision and execution cost** workbench backed by
`backend/lab/runtime.py` and additive `/api/runtime/*` routes. When the workbench is not used, v1
generation, training, session, cache, RNG and trace paths are unchanged; the module only runs on
explicit requests, keeps state in workspace memory and never writes files, contacts the network or
mutates active model weights/session state.

Routes:

- `GET /api/runtime/state` — active-binding (`workspace_id`, `model_revision`, `model_id`, weight/tokenizer
  fingerprints), model summary, CPU thread settings, current profile/result, last cost chart, last
  attention comparison, last precision experiment, verified/rejected precision paths, dtype probes,
  limits, formulas, labels, events and invalidation record. Available while a model is unloaded.
- `GET /api/runtime/definitions` (optional `?download=1`) — formulas, bounds, dtype tolerances,
  supported sweeps, precision path catalog and labels.
- `POST /api/runtime/profile/start` — arms an opt-in profile with bounded `prompt` (≤512 chars, ≤64
  tokens), `max_new_tokens` (1–32), `warmup` (0–3), `trials` (1–5), `trace_overhead` and `per_op`
  toggles. Does not measure until stepped/run.
- `POST /api/runtime/profile/step` — executes exactly one real boundary (trial setup, warmup forward,
  prefill+first sample, decode+sample, trace overhead, per-operation timing or finalize).
  `POST /api/runtime/profile/run` loops the same boundaries up to bounded `max_steps` (1–256) and
  stops immediately when paused. `pause` / `resume` measure and exclude the user pause interval;
  `stop` ends the run; `reset` clears only profile state.
- `POST /api/runtime/attention/compare` — compares reference dense attention against tiled online
  softmax (and `F.scaled_dot_product_attention` when verified) for bounded `batch` (1–4), `heads`
  (1–8), `context` (1–256), `width` (8–512, divisible by heads), `dtype`
  (`float32`/`float64`/`bfloat16`/`float16`), `mask_mode` (`none`/`causal`/`key_visible`/
  `causal_key_visible` with bounded `key_visible`), optional `masked_rows`, `tile_size` or explicit
  uneven `block_sizes` summing to context, and bounded `trace_rows`/`repeats`.
- `POST /api/runtime/cost` — live measured sweep over `batch`, `width`, `context` or `dtype` with
  bounded fixed settings and ≤9 unique values per chart. Each point runs real seeded Q/K/V generation,
  dense reference, tiled online softmax and the optimized backend (when present and verified) with
  warmup+repeats spread.
- `POST /api/runtime/precision` — runs bounded real forward/backward steps (`steps` 1–4, `lr`
  1e-6–0.5, `optimizer` `sgd`/`adamw`, `loss_scale` 1–65536, optional auto growth/backoff) on cloned
  slices of active model weights using a verified precision path. Optional `inject_nonfinite_step`
  (labelled diagnostic) writes NaN/Inf into one gradient to verify overflow detection, skipped
  optimizer step, unchanged parameter digest and scale backoff. Unverified paths/controls are refused
  with 409 `unverified_path`/`unverified_feature`.
- `POST /api/runtime/reset` — clears volatile profile/chart/attention/precision results while keeping
  the workspace binding and verified precision paths.

Math and accounting:

- Profiling measures warmup forwards, prefill `Session.process_pending` time, time to first token
  (`prefill + first sample`), decode forward time, sampler time and inter-token latency
  (`decode forward + sample`) locally with `perf_counter_ns` on fresh greedy `Session` trials. Raw
  per-trial/per-token values and min/median/mean/max/stdev spreads are reported. Pauses and gaps
  between API calls are never inside a measured operation and are tracked separately as excluded
  `paused_ms` and `idle_gap_ms`.
- Per-operation timing uses one real stepped `Model.start_forward` pass and times every operation
  boundary (`q_proj`, `scores`, `softmax`, `value_mix`, `mlp` projections, …), reporting counts,
  totals, means, maxima and shares; stepped total versus plain forward is reported because stepping
  itself adds measured overhead. Trace overhead compares an untraced forward (no hooks/event
  sink/stepping) with real `Session.ensure_trace()` capture on the same prompt/CPU, plus captured
  Trace tensor bytes.
- Storage separates **measured** live tensor bytes (unique parameter storages, live K/V cache,
  captured trace tensors, probe optimizer state), **logical** elements×bytes and **estimated**
  architecture formulas (transient activation working sets, full-model AdamW moments). The isolated
  inference profile session's optimizer state is explicitly `not materialized` (measured null) while
  its estimate is reported; unobservable allocator/kernel/accumulation details are labelled.
- Attention reference is dense softmax over masked scores in the requested dtype with NaN→0 for
  fully masked rows. Tiled online softmax iterates key blocks (fixed tile with shorter final block or
  explicit uneven `block_sizes`), maintaining running row maxima `m`, sums `l`, rescale factor
  `alpha = exp(m_old - m_new)` and accumulator `acc`; output is `acc / l` when `l > 0` and exactly 0
  when `l = 0`. Selected trace rows show per-block block max, running max, alpha, block sum, running
  sum, normalization factor `1/l` and final output. Parity (`max abs/rel/mean diff`, `allclose`,
  finiteness, masked-row zero check) is measured for every dtype/tile/mask combination.
- The optimized backend is reported available/verified only after a real call whose shape/dtype/
  finiteness, parity against dense within dtype tolerance and masked-row zero check all pass; any
  failure is returned with a reason and excluded. Unknown dtypes are rejected with 400
  `unsupported_dtype`; each dtype is also probed with a real matmul/softmax/backward before chart
  points are timed.
- Precision paths (`full_fp32`, `full_fp64`, `bf16_autocast`, `bf16_lowp`, `fp16_autocast`,
  `fp16_lowp`) are each verified with a real forward/backward on cloned weight-slice probes against a
  float64 reference (logits parity within dtype tolerance, finite gradients, loss-scaling check).
  Only verified paths expose usable controls. Low-precision paths keep fp32 master weights; loss
  scaling multiplies loss by `scale`, unscales gradients, detects non-finite scaled/unscaled
  gradients, skips the optimizer step with unchanged parameter digests, clears gradients and backs
  off scale (×0.5, min 1); auto scale grows (×2, max 65536) after consecutive finite steps.
- Every payload is bound to `workspace_id`/`model_revision`/`model_id`/weights/tokenizer; a model
  swap/unload/weight/tokenizer change invalidates and releases volatile runtime results and records
  the invalidation reason.

Verification: focused checks live in `backend/tests/test_v2_runtime.py` (uneven-block/mask/masked-row
tiled-vs-dense parity across dtypes, measured/logical/estimated storage and unsupported dtype,
precision overflow skip/backoff/unverified-path rejection/active-weight preservation and
invalidation). `scripts/bench_v1.py` measures same-machine default v1 with tracing disabled before
and after changes. On the development CPU (`LAB_THREADS=4`, SmolLM2-135M-Instruct, 7 trials) the
medians before → after were: short-prompt forward 89.41 → 89.12 ms, 36-token forward 182.08 → 180.63
ms, 8-token greedy generate total 1614.33 → 1615.00 ms, first prefill 92.99 → 93.01 ms and decode
forward 59.26 → 60.03 ms (noise-level deltas; trace was never created in either run).

## Two virtual ranks and continuous decode batching

The **Experiments** tab's runtime workbench includes sections 5–6 backed by `backend/lab/parallel.py`
and additive `/api/runtime/parallel/*` + `/api/runtime/batch/*` routes stored in the existing
workspace `runtime_manager` (same binding/invalidation as ticket 56). When unused, v1 generation,
training, session/cache/RNG, tracing and earlier features are untouched. No files are written, no
network is used and the active workspace model/session is never mutated. All distributed teaching
experiments use real PyTorch tensors on this CPU with two **virtual ranks inside one process**:
parity differences and measured cache/wall-clock values are measured; virtual-rank timelines,
pipeline bubbles and padded-batch costs are explicitly labelled simulated/derived/estimated.

Routes:

- `GET /api/runtime/parallel/definitions` (optional `?download=1`) — bounds, supported modes,
  defaults, tiny-decoder geometry, formulas and labels. Also summarized in `/api/runtime/definitions`.
- `POST /api/runtime/parallel/run` — flat body with `mode` (`data`/`tensor`/`pipeline`) and bounded
  mode config:
  - `data`: `batch` 2–8 (uneven shards allowed, e.g. 5 → 3+2), `seq_len` 1–16, `vocab` 4–64,
    `hidden` 4–64, `seed`, optional `ranks` (must be 2). Splits rows unevenly, computes real local
    logits/losses/backward gradients, all-reduces gradient sums and valid-token counts and divides
    once by the summed valid-token count. Returns gathered logits, weighted-gradient parity against
    one-rank reference, naive equal-rank-average mismatch, rank shards, collectives with payload/
    ring bytes, replicated vs partitioned storage and a simulated rank timeline.
  - `tensor`: `batch` 1–4, `seq_len` 1–16, `hidden` 4–64, `ff` 4–128 divisible by 2, `seed`,
    optional `ranks` (must be 2). Column-splits `W_up [hidden, ff]` and row-splits
    `W_down [ff, hidden]`, computes `h_r = gelu(X @ W_up_r + b_up_r)` and `partial_r = h_r @ W_down_r`,
    then all-reduces (sum) partial outputs and adds bias once. Returns output/intermediate parity,
    shard shapes, all-reduce payload/ring bytes and partitioned-vs-replicated storage. Non-divisible
    `ff`, empty shards or unsupported rank counts are rejected with 400 `unsupported_partition`.
  - `pipeline`: `layers` 2–8, `microbatches` 1–8, `microbatch_size` 1–4, `seq_len` 1–16,
    `hidden` 4–64, `transfer_units` 0–4, optional `stage_layers` (two positive integers summing to
    `layers`; default `ceil(L/2), floor(L/2)` e.g. 5 → 3,2), `seed`, optional `ranks` (must be 2).
    Runs real residual GELU layer stacks over microbatches and compares stacked outputs with a
    single-stage reference. Returns a deterministic simulated-cost timeline with
    back-to-back stage 0 work, transfer hand-offs, stage 1 waits/bubbles, `busy_units`,
    `bubble_units = makespan * ranks - busy_units`, utilization, execution order and stage-to-stage
    send/recv bytes. Invalid/empty stage splits or unsupported ranks are rejected with 400
    `unsupported_partition`.
- `POST /api/runtime/batch/reset` — creates a bounded continuous decode scheduler in this workspace
  (`manual_barriers` boolean, optional `seed`/`model_seed`). Uses a tiny synthetic untrained causal
  LM (vocab 64, hidden 16, 2 heads, 1 layer, context 64) with a real per-request K/V cache tensor
  and a real per-request `torch.Generator` seeded from that request's `seed`.
- `POST /api/runtime/batch/request` — adds a bounded request: `prompt_tokens` (1–16 IDs in 0..63) or
  seeded `prompt_length` 1–16, `max_new_tokens` 1–16, `seed`, optional `label`, `sample_mode`
  `sample`/`greedy`, `temperature` 0.1–2.0 and `stop_token` 0–63. In auto mode it is admitted/prefilled
  at the next boundary (immediately between calls); with manual barriers it stays queued with zero
  cache bytes until an explicit barrier. Starting a request prefills its own K/V tensors; each decode
  step samples from that request's own RNG stream and forwards the generated token against its own
  cache.
- `POST /api/runtime/batch/step` — bounded `steps` 1–16: each round decodes only active requests,
  records attended token slots (simulated cost units), measured wall-clock ms, active/queued sets and
  generated tokens, frees caches of requests that reached length or `stop_token`, and in auto mode
  admits queued requests at the end-of-round boundary. In manual barrier mode a step with only
  queued requests returns 409 `barrier_required`.
- `POST /api/runtime/batch/run` — loops the same rounds up to `max_steps` 1–64 until all active
  requests finish, the step budget ends, or manual barriers stop admission (`barrier_required`).
- `POST /api/runtime/batch/barrier` — manual synchronization barrier: admits queued requests up to
  bounded active capacity (max 8 of max 16 requests), records admitted/active/queued sets and cache
  bytes in the local timeline and increments `barrier_count`.
- `POST /api/runtime/batch/cancel` — cancels one active or queued request by `request_id`,
  releasing only that request's cache tensors (`released_cache_bytes`) and leaving every other
  request's cache, tokens and RNG state unchanged. Unknown IDs return 404 `request_not_found`;
  repeated cancellation is idempotent; cancelling a finished request returns 409 `request_finished`.
- `GET /api/runtime/state` — includes `parallel` (last experiment) and `batch` (current scheduler
  state, requests, timeline, costs and labels) alongside ticket 56 fields. Both are cleared by
  `POST /api/runtime/reset`, workspace release, and invalidated with reason
  `model_or_workspace_changed` when the workspace model revision/model/weights/tokenizer changes.

Accounting and labels:

- Output/gradient parity, cache bytes, per-request RNG state digests, measured step wall time and
  decoded tokens come from real computation in Python/PyTorch and are labelled measured/authoritative.
- Data parallel uses valid-token-weighted reduction: `grad = all_reduce(Σ local gradient sums) /
  all_reduce(Σ valid token counts)`, matching the single-rank mean loss gradient; the naive equal
  rank-average gradient is reported separately as derived and does not match when valid counts differ.
- Tensor parallel partitions `W_up`, `b_up` and `W_down` across two ranks (each rank's parameter
  bytes exclude the other's shard) and replicates only the down bias; communication bytes are derived
  from the real reduced tensor shape (`ring = 2*(R-1)/R × payload`, equal to payload for R=2).
- Pipeline bubbles, stage timelines, queue depth and token-slot cost units are deterministic
  simulations in one process, not multi-device timings. Stage parameter placement is partitioned;
  boundary transfer bytes derive from real microbatch activation shapes. Real tensor work still
  runs on this CPU and output parity is measured against one stage.
- Continuous batching keeps only one copy of each request's live cache; finished/cancelled caches are
  released. Static padded cost (`N × max planned rounds × max total sequence length` token slots
  and padded cache estimate) is simulated/estimated from shapes; continuous token slots sum each
  eligible request's attended lengths `P+1..P+G` (`G*P + G*(G+1)/2`, excluding cancelled requests),
  live cache bytes and step latency are measured. Padding waste compares static padded slots minus
  continuous slots; no hardcoded speed-up claim is stored.

Verification: focused checks live in `backend/tests/test_v2_parallel.py` (single-rank parity for
uneven data-parallel shards and weighted vs naive gradients, tensor-parallel shard shapes/parity and
unsupported partitions, pipeline uneven stage order/bubbles/transfer bytes and unsupported splits,
RNG/cache isolation under cancellation, stopped sequences, manual barriers, padding cost and
runtime-manager binding/invalidation). Frontend typecheck and a temporary-output Vite build were
run without touching `frontend/dist`. Browser smoke uses an isolated server port with a temporary
`LAB_DIST` and private workspace roots; v1 default behavior is unchanged when these panels are unused.

## Clean-start verification, limits and troubleshooting

### Supported capability map

The v1 manual Flow and the Explore/Tinker tabs remain the baseline. All v2 additions are additive routes/workbenches and stay inactive (or untouched) when unused; authoritative logits, hooks, cache, edits, losses, gradients, optimizer updates and stop decisions stay in Python and are bound to `model_revision`.

| Area (tickets) | Workbench / routes | Summary |
|---|---|---|
| v1 baseline | Flow, Explore, Tinker, `/api/state`, `/api/compose`, `/api/generate`, `/api/trace`, `/api/controls…` | Manual next-token flow, tokenizer/embeddings/attention/MLP/residual/cache/sampling/weights/surgery/training panels and the original generation routes. |
| 01–09 debugger | **Debug** tab, `/api/control/*` | Event-sourced operation index, resumable forward/runner stepping, prompt/chat/template/encode/prefill/decode stages, run/pause/step/seek/bookmark/breakpoints/branches, tensor slices/charts and reversible scalar/slice/transform child edits with explicit before/after comparison and undo/redo. |
| 10–22 inspectors | Tokens, Embeddings, Attention, MLP, Residual, Cache, Sampling, Weights, Surgery tabs and `/api/{text,embeddings,positions,qkv,scores,mix,mlp,readout,sampling,cache,weights,surgery}/*` | Byte/merge/template tracks, embedding/position edits, normalization/residual reconstruction, QKV/head views, attention scores/masks/softmax, value transport, neuron/MLP forward, logit lens/DLA, sampler stage stepping and constraints, cache audit/stale policies, parameter inventory/precision edits, structural surgery. |
| 23–30 3D & experiments | Shared viewport, volume/geometry/attention/cache/memory/circuits/compare/notebook/sweep routes + **Experiments** | Demand-rendered selectable 3D views with 2D/table equivalents, activation-volume matrices, fixed-basis geometry, memory/cache storage views, circuits/search, paired compare, saved experiment records, bounded grids/sweeps with redaction. |
| 31–39 model workshop | Workspace isolation/files, picker, registry, GPT-2 adapter, rotary variants, **Model builder**, MoE/encoder-decoder/SSM routes, model compare | Loopback owner-private workspaces/files, inspect-before-load local checkpoints, GPT-2/Qwen2/Mistral-style documented subsets, trainable tiny builders, MoE routing, encoder/cross-attention/selective SSM experiments and cross-model comparison. |
| Fast scratch training | `/api/scratch`, `/api/scratch/start`, `/api/scratch/pause`, `/api/scratch/resume`, `/api/scratch/stop`, `/api/scratch/more`, `/api/scratch/write`, `/api/scratch/use` | One plain PyTorch CPU training run per workspace (`backend/lab/scratch.py`) on `llama_2l_byte` (Small, Medium, Large) reading Grimms’ fairy tales, Alice in Wonderland (`backend/lab/data/`), or in-memory own text (2,000–2,000,000 chars, never logged or saved). Works with no model loaded and without holding the workspace model lock; saves finished checkpoints to `BuiltModelStore` marked trained from scratch and swaps via the safe model swap path on `/api/scratch/use` (with `expected_model_revision`). Worker threads share 12 cores via `min(4, max(1, 12 // active_runs))` using thread-local OpenMP settings. |
| 40–51 training | Corpus, Tokenizer, Batch, Loss, Backward, Optimizer, **Training**, checkpoints, **Evaluation**, **Adapt**, **Preference**, **Distillation** | Curated local datasets, byte-level BPE training, batch construction, loss/backward/optimizer inspection, controllable Fit jobs with pause/resume/checkpoints, held-out evaluation/compare, selective/LoRA adapters, DPO/reward/preference, teacher→student distillation and safe portable weights export. |
| 52–59 experiments & teaching | Sampling, Experiments, Learn, Guided tour/lessons, layouts | Speculative decoding, constrained JSON/literal decoding and mock tool exchange, local document retrieval, tiny image→connector→decoder trace, runtime/precision cost profiling, two virtual ranks + continuous batching, sparse-feature probes/SAEs, teachable lessons/challenges, keyboard command search/layouts. |
| 60 release | `README.md`, `run.sh`, `setup.sh`, `scripts/frontend_build_stamp.py` | Stale-v1-dist upgrade detection, full import/syntax setup check, clean isolated CPU verification evidence, measured limits, troubleshooting and one focused regression test for resumed edit-child comparison. |

Each workbench reports its active limits/bounds and definitions through its own `GET /api/<feature>/state` and `GET /api/<feature>/definitions` (most support `?download=1`), so the values below are defaults and the JSON definitions are authoritative for that build.

### Measured limits and verification evidence

This is a record of one release check on one older laptop. The newer [Flow timing](#flow-at-200-tokens) comes from a different computer. File names, times, token rates and test counts below belong to that machine and that build. Expect different ones on yours.

Verification machine: Debian Linux, CPU-only Intel Core i7-3615QM (4 cores / 8 threads, 2.30 GHz), 15 GiB RAM; Python 3.12.16, `torch 2.16.0+cpu`, Node v26.15.1. Default `SmolLM2-135M-Instruct` (30 layers, hidden 576, 9 query / 3 KV heads, vocabulary 49,152, context 8,192 tokens) was copied/local-only; no network model download was needed. A clean temporary working copy (all source + local `.venv`/`node_modules`/model assets, no repo private data) was used on isolated ports with temporary `LAB_WORKSPACE_DIR` roots.

- **Stale v1 UI upgrade:** starting with the checked-in v1 `frontend/dist` (`index-BPVl5OY8.js`, no stamp), `LAB_PORT=8850 LAB_WORKSPACE_DIR=/tmp/... ./run.sh` detected the missing stamp, ran setup/import checks, rebuilt the UI and wrote `frontend/dist/.build-stamp`; it then served the current v2 bundle (`index-C_y7rfe_.js` / `index-C-nq7d-8.css`). A second `./run.sh` skipped the build and reused the stamped dist; changing a frontend source rebuilt it; `REBUILD=1 ./setup.sh` forced a rebuild and `./setup.sh` with a matching stamp reported “already built from current sources”. `./setup.sh` skip check took 8.8 s; forced frontend rebuild 11.6 s; warm `./run.sh` startup to HTTP 200 was 3.3 s with about 1.10 GiB RSS (peak ~1.34 GiB). The temporary copy was 1.5 GiB on disk (`.venv` 1.1 GiB, `frontend/node_modules` 273 MiB, `models` 260 MiB).
- **Ordinary v1 generation:** from `The capital of France is`, 8 default-sampled tokens took 1.56–1.59 s wall (about 5.0 tokens/s end-to-end), producing ` the Latin name "Paris," which is`; measured first forward/prefill 92–103 ms, later decode forwards 57–61 ms and sampler/record construction 125–147 ms per token (the first sample includes setup). Greedy 4-token generation after closing the debugger control took 0.81 s and produced ` Paris. Paris is`. Timings include full sampler diagnostics/record generation and vary with CPU load/threads.
- **Debug prompt → pause → scalar child edit → resumed generation:** HTTP smoke on the isolated CPU server with greedy `seed=42`, prompt `The capital of France is`, `max_tokens=4`: control reached `paused` with `stop_reason=pause_requested` at a real operation boundary after 340 stepped operations (not committed, RNG/cache unchanged). Scalar preview at prefill event `#12` (`q`, shape `[1,1,9,64]`) changed the selected coordinate `0.392092 → 1.0` with one affected coordinate. Applying it returned `parent_untouched=true`, `unchanged_before_edit=9`, `first_diverged_event=12`, changed downstream `q` (`max|Δ|≈0.608`) and `scores` (5 cells, `max|Δ|≈0.096`); the retained parent history fingerprints and live session revision/cache stayed identical. Resuming the parent generation produced ` Paris. Paris is` (`[7042,30,7042,314]`), matching a fresh reference control exactly; v1 generation still worked after closing the control.
- **Tiny model train → save → reload in a fresh process:** builder preset `llama_2l_byte` created a 26,816-parameter byte model; a 12-document synthetic split (7 train / 3 validation / 2 test rows) trained 4 AdamW updates with train loss `5.5409 → 4.3750 → 4.3179 → 3.1754` (drop 2.3655, 60 tokens, 4 updates). Saving checkpoint `ckpt-t60-saved-a6400f733f` wrote 1,000,704 bytes of manifest/config/tokenizer/safe weights/job state. The greedy 6-token prediction for `doc 00:` before shutdown was `[32,32,32,32,32,32]` (`"      "`). After terminating and starting a fresh server process on the same owner/workspace root, the workspace reopened with the same checkpoint persisted, the before-reopen untrained model predicted `[58,58,58,58,58,58]` (`"::::::"`), and `POST /api/checkpoints/<id>/reopen` validated and loaded the snapshot at `model_revision 3`; the reloaded model again predicted exactly `[32,32,32,32,32,32]`.
- **Browser/UI smoke (WebGL disabled, isolated port):** current v2 build loaded with no page/console errors; v1 Flow prompt/apply/generate appended tokens and rendered ` the Latin name "Paris,"`; Debug started, ran to complete, exposed a `q` tensor event, rendered the slice grid, previewed and applied a scalar child edit showing “parent control/session untouched”, before/after/Δ comparison table/chart, and undo restored the baseline; Learn showed all five computed operations, lessons and glossary; Model builder and Training workbenches rendered with their controls. Debounced preview requests cancelled by navigation (`net::ERR_ABORTED`) are expected. Frontend checks in the repo: `npx tsc --noEmit` passed, temporary-output Vite build passed (only the existing >2000 kB chunk-size warning; main JS ≈4.14 MB / ≈1.07 MB gzip), `node scripts/check_glossary.mjs` passed (421 term references across 146 files, 191 glossary entries). Focused backend regression `backend/tests/test_v2_edit.py` passed 3/3, including the new resumed-child horizon test; no broad suite was run.
- **Blocker found and fixed:** an edit child built at an early pause was capped at 64 events past the parent’s then-current last event, so “Run child to compare” stalled permanently after approximately 64 extra operations even after the parent resumed. `backend/lab/edits.py` now extends the child’s replay horizon on demand up to the per-control replay budget (`max_replay_steps`, default 20,000) and uses the requested `max_steps`; `test_child_run_extends_past_parent_pause_horizon` covers it. The other blocker found and fixed was the stale-dist launch above.

### Flow at 200 tokens

The first `/api/flow` request for a 200-token text runs the model once, keeps the trace, and fills the KV cache from it. The target is under 1,500 ms. The test checks the time, the token and cache counts, and that the next predicted token matches:

    LAB_THREADS=6 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 .venv/bin/python -m pytest -q backend/tests/test_flow.py -k cold_200_tokens

Checked on 2026-12-30 with commits `6d891ee` and `fb5b7eb`. The computer was idle and ran one process at a time: Ubuntu 24.04 virtual machine, AMD EPYC 9V45 (8 cores, 16 threads), 62 GiB RAM, Python 3.12.3, `torch 2.16.0+cpu`, the bundled SmolLM2-135M-Instruct. Each process did the same warm-up as the test. “Cold” means an empty cache and no trace. “Warm” repeats the same request. Times stop before the JSON is decoded.

| Threads | Version | Processes | Cold: median (range) | Warm: median (range) |
|---|---|---|---|---|
| 6 | `6d891ee` | 8 | 279 ms (239–333), 40 requests | 98 ms (86–108), 40 requests |
| 6 | `fb5b7eb` | 8 | 282 ms (247–327), 40 requests | 97 ms (87–118), 40 requests |
| 6, fixed to six cores | `6d891ee` | 2 | 344 ms (309–380), 10 requests | 116 ms (110–130), 10 requests |
| 6, fixed to six cores | `fb5b7eb` | 2 | 354 ms (333–412), 10 requests | 118 ms (109–125), 10 requests |
| 4 | `fb5b7eb` | 1 | 421 ms (406–435), 3 requests | 98 ms (97–100), 2 requests |
| 2 | `fb5b7eb` | 1 | 611 ms (587–662), 3 requests | 122 ms (121–124), 2 requests |
| 1 | `fb5b7eb` | 1 | 1,096 ms (1,060–1,138), 3 requests | 142 ms (141–142), 2 requests |

Every request met the target, and the two versions gave the same top token and chance. The difference between them is smaller than the spread between runs, so this shows no slowdown. With other server tests running at the same time, six-thread cold requests took 358–521 ms. An older record from before this check has cold times of 952–3,207 ms. Its slowest runs shared the computer with other tests, and it did not note the processor, so the two records cannot be compared directly. A slower or busy computer can still miss the target.

To see the times instead of only pass or fail, run `./setup.sh --dev` once, then paste this from the repository root. It works in a new temporary folder and deletes only that folder when it ends. Your settings and saved work are not touched.

```bash
(
set -eu
old=
work=$(mktemp -d "${TMPDIR:-/tmp}/flow-200.XXXXXX")
trap 'rm -rf -- "$work"' EXIT
export LAB_THREADS=6 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 LAB_WORKSPACE_DIR="$work/data"
cat > "$work/flow_200.py" <<'EOF'
import sys, time
label, root = sys.argv[1:]
sys.path.insert(0, root + "/backend")
from fastapi.testclient import TestClient
import server
c, S = TestClient(server.app), server.S
c.post("/api/compose", json={"mode": "raw", "raw": "Warmup prompt"})
c.get("/api/flow")
ids = server.tok.encode(" ".join(["The capital of France is Paris and the river Seine flows through it."] * 14))[:200]
def ask():
    t = time.perf_counter(); r = c.get("/api/flow"); ms = (time.perf_counter() - t) * 1000
    assert r.status_code == 200 and len(r.json()["tokens"]) == len(S.cache) == 200
    return round(ms)
cold = []
for _ in range(5):
    with S.lock:
        S.compose.update(mode="raw", raw=server.tok.decode(ids)); S.set_ids(ids); S.reset_cache()
        S.trace, S.trace_dirty = None, True
    cold.append(ask())
print(label, "cold", cold, "warm", [ask() for _ in range(5)])
EOF
if [ -n "$old" ]; then
  mkdir "$work/old"
  git archive -o "$work/old.tar" "$old" backend
  tar -xf "$work/old.tar" -C "$work/old"
  ln -s "$PWD/models" "$work/old/models"
fi
for round in 1 2 3; do
  .venv/bin/python "$work/flow_200.py" current "$PWD"
  if [ -n "$old" ]; then .venv/bin/python "$work/flow_200.py" "$old" "$work/old"; fi
done
)
```

As written it times only the code you have, so it also works in a shallow clone. To compare with another commit, change `old=` to, for example, `old=6d891ee`. That commit must be in your clone. Run nothing else at the same time.

### Key resource limits and defaults

| Setting / limit | Default | Notes |
|---|---|---|
| `LAB_THREADS` | one per real core | CPU intra-op threads for torch; lowers/raises throughput. |
| `LAB_HOST`, `LAB_PORT`, `LAB_ALLOW_LAN` | `127.0.0.1`, 8800, off | Non-loopback hosts are refused unless LAN opt-in is explicit; no login/auth for untrusted networks. |
| `LAB_WORKSPACE_TTL`, `LAB_MAX_WORKSPACES` | 3600 s, 8 | Idle live tab runtimes released; when every place is taken by a tab that still sends requests, a new one gets 429 `workspace_quota_exceeded` with `Retry-After`, and the page retries by itself. |
| `LAB_WORKSPACE_SILENCE`, `LAB_WORKSPACE_LEAVE_GRACE`, `LAB_MAX_KEPT_WORKSPACES`, `LAB_KEEP_FREE_BYTES` | 300 s, 30 s, 8, 2 GiB | When every place is taken, the tab silent longest is released, but only if nothing unsaved can be in it (every request that is not known to only read counts as unsaved work). A page that said goodbye on `pagehide` (`POST /api/workspace/leave`) counts as silent after the shorter leave grace (never longer than `LAB_WORKSPACE_SILENCE`); a later request for that workspace cancels the goodbye, and a returning page reopens it by itself. Silent tabs with unsaved changes stay in memory and stop counting as a taken place, up to this many and while this much memory is free. Any place but the first also needs 512 MiB free (or this setting, if lower). |
| `LAB_MAX_REQUEST_BYTES` | 64 MiB | Bounded request body; oversized requests are refused before allocation. |
| `LAB_MAX_FILE_BYTES`, `LAB_FILE_TTL_SECONDS`, `LAB_WORKSPACE_MAX_FILES`, `LAB_WORKSPACE_MAX_BYTES` | 5 MiB, 86,400 s, 64, 20 MiB | Owner-private workspace files; per-file retention can override TTL (`null`/Keep = forever); files persist across runtime expiry/restart. |
| Model registry: `LAB_MODEL_MAX_ALLOC_BYTES`, `LAB_MODEL_MAX_PARAMS`, `LAB_MODEL_MAX_SHARD_BYTES`, `LAB_MODEL_MAX_TOTAL_BYTES`, `LAB_MAX_TOKENIZER_BYTES` | 2 GiB, 500,000,000, 2 GiB, 2 GiB, 64 MiB | Inspect-before-load; config 1 MiB, safetensors header 64 MiB, shard index 16 MiB; local roots only. |
| Builder `LAB_BUILDER_MAX_PARAMS` | 10,000,000 | Scratch models are CPU-trainable classroom sizes; SmolLM/GPT-2 checkpoints are not rewritten in place. |
| Debug/history: `LAB_CONTROL_LEASE`, `LAB_HISTORY_MAX_EVENTS`, `LAB_HISTORY_MAX_CHECKPOINTS`, `LAB_HISTORY_MAX_BYTES` | 30 s, 2,048 events, 12 checkpoints, 64 MiB | Bounded event index/checkpoints; replay budget 20,000 operations, default run/`run-until` max 2,048 steps (max 16,384), control `max_tokens` ≤4,096. |
| Tensor/edit workbench bounds | — | Slices ≤4,096 elements, response ≤2 MiB, capture ≤32 MiB, cache budgets 64 MiB; edit previews ≤64 cells / compares ≤256 cells, 32 undo levels; zero/copy/transform validation is finite-only and atomic. |
| Training: `LAB_FIT_MAX_JOBS`, `LAB_FIT_TTL`, `LAB_FIT_MEMORY_LIMIT_MB` | 4, 3600 s, 512 MiB | Default training config: 50 max updates, 2,000 batches, 32 eval examples max, 8 sample prompts ≤128 new tokens, seed 42; points 5,000, batch log 2,000, samples 600, pins 4, edit log 256, events 256; `LAB_FIT_NOISY_TOKENS=32`. |
| Checkpoints: `LAB_CHECKPOINT_RETENTION`, `LAB_CHECKPOINT_MAX_STATE_TENSOR_BYTES`, `LAB_CHECKPOINT_MAX_MODEL_TENSOR_BYTES`, `LAB_CHECKPOINT_MAX_PORTABLE_BYTES`, `LAB_CHECKPOINT_MAX_PORTABLE_UNCOMPRESSED` | 8, 4 GiB, 2 GiB, 64 MiB, 512 MiB | Atomic owner-private snapshots; checksums/config/shapes/finiteness validated before replacement; portable weights export excludes prompts/rows/job state. |
| Corpus/tokenizer workbenches | — | `LAB_CORPUS_*` defaults: 16 datasets, 5 MiB/source, 20,000 rows, 2,000,000 chars/row, 16 transforms, 32 filters, 96 MiB stored; near-duplicate grouping 3,000 rows/2M chars; corpus state exposes live limits. |
| Experiment workbenches | — | Speculative decoding target+draft ≤`LAB_SPEC_MAX_TOTAL_BYTES` 3 GiB; structured decoding literals 1–16 choices ≤128 chars (≤512 bytes), JSON Schema ≤12k chars/depth 4/96 nodes/16 props/16 items (default array max 4), strings ≤64 code points, numbers ≤24 chars, tokens/run ≤64, max steps ≤256; retrieval ≤12 files, ≤120k chars/file, ≤200 chunks, ≤1,024 prompt tokens, ≤32 new tokens; image input ≤512 KiB/512 px/262,144 pixels; runtime/parallel/features bounds are reported by their definitions routes (for example features: ≤512 samples, ≤32 MiB capture, SAE width 1–32, 1–300 train steps, probe 1–500 steps). |

The server reports live limits in each workbench `state` payload and the authoritative bounded schema in `GET /api/<feature>/definitions`; environment overrides are read by the corresponding modules. All computations/limits are CPU memory-bound; larger models or parallel work increase RAM/CPU time rather than using a GPU.

### Troubleshooting

- **Launch/build**
  - `Node.js not found` / too old for Vite: install Node 20.19+ or 22.12+ and ensure `node`/`npm` are on `PATH`; if Node is managed by nvm and not loaded in the current shell, run `source "$HOME/.nvm/nvm.sh" && nvm use <version>` or prepend its bin directory (for example `export PATH="$HOME/.nvm/versions/node/v26.15.1/bin:$PATH"`). `./setup.sh` then refreshes the stamped UI. `python3 -m venv` missing: install `python3-venv` or use `uv`.
  - Browser still shows the old v1 UI: run `./run.sh` (it detects a missing/stale `frontend/dist/.build-stamp`) or force `REBUILD=1 ./setup.sh`; hard-reload the tab. If using `LAB_DIST=/path`, that directory is served verbatim and is not stamped—point it at a current build.
  - Port already in use: choose another port with `LAB_PORT=9000 ./run.sh` (different `LAB_WORKSPACE_DIR`/`LAB_DIST` keeps smoke tests isolated).
  - `Refusing to bind to a non-loopback address without explicit opt-in`: use loopback or explicitly set `LAB_ALLOW_LAN=1 LAB_HOST=0.0.0.0` only on a trusted network; same-origin rules still apply.
  - Model download fails/offline: existing `models/SmolLM2-135M-Instruct/{config.json,tokenizer.json,model.safetensors}` is reused; copy those files from another machine or set `LAB_MODEL` to a valid local Llama-architecture folder. `setup.sh` skips the download when both model files exist.
- **Model/workspaces/data**
  - `model_unloaded`/no model loaded: choose a compatible local checkpoint in the picker or build one in **Model builder**; durable owner files/records remain accessible.
  - Local model rejected: read the structured `error.details.reason` (missing files/shards, `shape_mismatch`, `transposed_weight`, unsupported flags/family, special-token mismatch, excessive allocation, unsafe path). Directories are read-only; the active revision is preserved on failure.
  - `429 workspace_quota_exceeded`: every place is in use by an active tab; the page shows “Glassbox is full right now” and opens by itself when one is free. To make room sooner, close tabs, restart the server (owner saves/checkpoints persist), or raise `LAB_MAX_WORKSPACES`.
  - `409 stale` / cursor or revision mismatch: another tab/model swap/control advanced the workspace; reload/read `/api/state` and retry with the current revision/cursor. Model swap/unload increments `model_revision` and invalidates traces/breakpoints/active jobs as labelled.
  - Saved work is missing in a new tab: saves belong to the workspace of the tab that made them; see [Running](#running). Go back to that tab, or export from it.
  - Lost owner access: the HttpOnly owner cookie is the capability key; clearing browser cookies loses access to saved records/files on that browser (data remains under `workspace-data/owners/` until deleted). Legacy `notebook-data/` is intentionally not auto-assigned to a new cookie.
- **Debug/edit and feature errors**
  - `423 busy`: one control owns the live session or a v1 generation stream is active; wait, pause/close/cancel, or let the 30 s lease expire. v1 generation is blocked while a control owns the session by design.
  - Edit refused: check `event_fingerprint`/cursor/selection bounds and finite values (`nonfinite_value`, `malformed_paste`, `stale`, `checkpoint_evicted`, `replay_steps_budget`). History is bounded (default 2,048 events/12 checkpoints) and evicts old checkpoints; start a fresh control if an old target was evicted. Edit children are isolated and extend their replay horizon within 20,000 steps; a zero intervention must match clean logits.
  - `409` feature-specific unavailable/rejected states (`requires_builder`, `unsupported_action`, `unverified_path`, `stale_image`, `stale_index`, `constraint_conflict`, `barrier_required`, `invalid_schema`, `capture_bounds_exceeded`, etc.) include structured recovery hints; each panel explains disabled controls (for example GPT-2 RoPE/gate disabled, state-space causal generation disabled, encoder-only causal generation disabled, a paused forward pass is not a safe live-cache/weights boundary). Finish stepping/restart or route to the documented endpoint.
  - Oversized/budget errors (`413 oversized`, replay/slice/capture/memory budgets) are reported before allocation where possible; lower sequence length/batch/sample counts or raise the documented operator env limit.
- **Training/checkpoints**
  - Ensure the split is ready (`/api/corpus/.../split`, train/validation rows) and the active model supports backward/optimizer (built dense causal decoders; check `/api/fit/state`). Only one paused/running fit job per workspace by default.
  - Non-finite loss/gradient stops or skips the update and reports the reason; checkpoint save writes only at a clean paused/completed boundary (partial accumulation is preserved explicitly), validates schema/checksums/shapes before replacement, and a corrupted/truncated snapshot is rejected without changing active weights. Resume/fork requires the saved corpus/split/batch-plan fingerprint; weights-only portable export intentionally cannot resume optimizer/cursor.
  - Models created in **Model builder** are randomly initialized (marked untrained) until training; models trained on **Train your own** are marked trained from scratch. Tiny-model loss drops and continuations demonstrate mechanics, not general language quality.
- **Quick health checks.** Keep the cookies: without them each request opens another workspace, and the last command closes the one you used.

    curl -s -c /tmp/gb.cookies -b /tmp/gb.cookies http://127.0.0.1:8800/api/model/status
    curl -s -b /tmp/gb.cookies http://127.0.0.1:8800/api/info
    curl -s -b /tmp/gb.cookies http://127.0.0.1:8800/api/state
    curl -s -b /tmp/gb.cookies -X POST http://127.0.0.1:8800/api/workspace/delete
    .venv/bin/python scripts/frontend_build_stamp.py --check
    node scripts/check_glossary.mjs

### Remaining limits / known constraints

- Single-process CPU toy: virtual ranks, pipeline timelines, padded-batch costs, memory estimates and some 3D projections are explicitly labelled simulated/derived; no GPU kernels, distributed launch, hosted storage, network tools or deployment/monitoring.
- Adapters cover documented subsets only (SmolLM/Llama-style, GPT-2 subset, selected Qwen2/Mistral-style flags, builder families); arbitrary remote checkpoints, pickle/torch.load, untrusted code or path traversal are rejected, and unsupported architecture capabilities are disabled with reasons rather than guessed.
- Interactive 3D relies on WebGL; without WebGL the UI remains usable through 2D/table fallbacks (verified with WebGL disabled), and no automatic motion is required. The main bundle is large (~4 MB JS) and triggers Vite’s informational chunk-size warning; it is not a build failure.
- In-memory live state (prompt/control pause, KV cache, unsaved training job) is intentionally not restored across process restart; deliberate owner saves, workspace files and checkpoints are persistent, while live state is rebuilt/recovered through the documented routes. Bounded history/replay/workspace quotas are real limits; raise the corresponding `LAB_*` setting or use a fresh control/split when needed.
- Root repository `frontend/dist` is gitignored and was left untouched during ticket 60 verification; existing installs rebuild it automatically on the next documented `./run.sh`.
